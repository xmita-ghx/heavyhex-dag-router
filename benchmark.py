"""
benchmark.py — Step 4 of heavyhex-dag-router

Runs:
  1. Pre-benchmark semantic equivalence verification (Guardrail A):
       - Exact dense Operator.equiv() for all circuits with n <= 10 qubits
       - Structural gate-multiset check for n > 10 qubits (avoids ~68 GB RAM)
  2. Full 3-tier ablation study across 20 MaxCut QAOA workloads on both
     FakeTorino and FakeMarrakesh (2 x 20 x 3 = 120 deterministic runs):
       - Baseline             : Qiskit optimization_level=3 (seed=42)
       - Layout_Only          : Stage 1 layout_mapper + opt_level=3
       - Full_HeavyHex_Router : Stage 1 + Stage 2 pre_routing + opt_level=3
  3. Saves all 120 rows to results/ablation_metrics.csv and prints a
     backend-by-backend summary table.
"""

import csv
import math
import os
import time

from qiskit.quantum_info import Operator
from qiskit.transpiler import PassManager, generate_preset_pass_manager
from qiskit_ibm_runtime.fake_provider import FakeTorino, FakeMarrakesh

from workloads import get_workloads
from layout_mapper import map_layout
from commuting_pass import CommutingRZZReorderPass, verify_gate_signature

# Fixed transpiler seed for deterministic offline reproduction
TRANSPILE_SEED = 42
PIPELINES = ["Baseline", "Layout_Only", "Full_HeavyHex_Router"]
RESULTS_CSV = os.path.join("results", "ablation_metrics.csv")


def run_equivalence_checks(workloads, backends):
    """
    Guardrail A: Verify Stage 2 (CommutingRZZReorderPass) never alters circuit
    semantics before running the 120-run benchmark suite.
      - n <= 10: exact unitary equivalence via Operator.equiv()
      - n >  10: exact gate/qubit/angle multiset preservation
    """
    unitary_passed = 0
    structural_passed = 0

    for backend in backends:
        for item in workloads:
            qc = item["circuit"]
            n = item["num_qubits"]
            _, mapping = map_layout(qc, backend)

            rzz_pass = CommutingRZZReorderPass(
                backend=backend,
                initial_mapping=mapping,
                use_noise_weights=True,
            )
            qc_opt = PassManager([rzz_pass]).run(qc)

            if n <= 10:
                if not Operator(qc).equiv(Operator(qc_opt)):
                    raise RuntimeError(
                        f"Unitary mismatch on {item['name']} ({backend.name})!"
                    )
                unitary_passed += 1
            else:
                if not verify_gate_signature(qc, qc_opt):
                    raise RuntimeError(
                        f"Gate signature mismatch on {item['name']} ({backend.name})!"
                    )
                structural_passed += 1

    print(
        f"[Guardrail A] Equivalence checks PASSED: "
        f"{unitary_passed} exact unitary (n <= 10), "
        f"{structural_passed} structural (n > 10).\n"
    )


def estimate_circuit_fidelity(circuit, backend):
    """
    Guardrail C: Estimate overall circuit fidelity as prod_g (1 - eps_g)
    across every calibrated 1-qubit and 2-qubit gate in backend.target.
    Computed in log-space (exp(sum(log(1 - eps)))) for numerical stability.
    """
    target = backend.target
    op_names = set(target.operation_names)
    log_fid = 0.0

    for inst in circuit.data:
        name = inst.operation.name
        if name in ("barrier", "delay", "measure", "reset"):
            continue
        if name not in op_names:
            continue

        qargs = tuple(circuit.find_bit(q).index for q in inst.qubits)
        gate_props = target[name]
        props = gate_props.get(qargs)

        # Handle symmetric 2-qubit calibration entries stored in reverse order
        if props is None and len(qargs) == 2:
            props = gate_props.get((qargs[1], qargs[0]))

        # Virtual gates (e.g., rz) have None error -> eps = 0.0
        if props is None or props.error is None:
            continue

        eps = min(max(float(props.error), 0.0), 0.999999)
        log_fid += math.log(1.0 - eps)

    return math.exp(log_fid)


def compile_circuit(qc, backend, pipeline, seed=TRANSPILE_SEED):
    """
    Compile one circuit under the requested ablation tier and return
    (transpiled_circuit, compile_time_ms).

    Timing starts BEFORE Stage 1 layout mapping so compile_time_ms honestly
    includes all custom pass overhead.
    """
    t0 = time.perf_counter()

    if pipeline == "Baseline":
        pm = generate_preset_pass_manager(
            optimization_level=3,
            backend=backend,
            seed_transpiler=seed,
        )
        transpiled = pm.run(qc)

    elif pipeline == "Layout_Only":
        # Guardrail B: Pin Stage 1 layout via initial_layout so SabreLayout is skipped
        layout, _ = map_layout(qc, backend)
        pm = generate_preset_pass_manager(
            optimization_level=3,
            backend=backend,
            initial_layout=layout,
            seed_transpiler=seed,
        )
        transpiled = pm.run(qc)

    elif pipeline == "Full_HeavyHex_Router":
        # Guardrail B: Pin Stage 1 layout AND inject Stage 2 right before routing
        layout, _ = map_layout(qc, backend)
        pm = generate_preset_pass_manager(
            optimization_level=3,
            backend=backend,
            initial_layout=layout,
            seed_transpiler=seed,
        )
        pm.pre_routing = PassManager([
            CommutingRZZReorderPass(backend=backend, use_noise_weights=True)
        ])
        transpiled = pm.run(qc)

    else:
        raise ValueError(f"Unknown pipeline: {pipeline}")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return transpiled, elapsed_ms


def measure_metrics(transpiled_qc, backend, compile_time_ms):
    """Extract native Heron CZ count, total depth, 2Q depth, fidelity, and time."""
    ops = transpiled_qc.count_ops()
    cz_count = int(ops.get("cz", 0))
    total_depth = int(transpiled_qc.depth())
    depth_2q = int(
        transpiled_qc.depth(
            lambda inst: len(inst.qubits) == 2 and inst.operation.name != "barrier"
        )
    )
    est_fidelity = estimate_circuit_fidelity(transpiled_qc, backend)

    return {
        "cz_count": cz_count,
        "total_depth": total_depth,
        "depth_2q": depth_2q,
        "est_fidelity": round(est_fidelity, 6),
        "compile_time_ms": round(compile_time_ms, 2),
    }


def save_results_csv(rows, filepath):
    """Write all ablation metric rows to results/ablation_metrics.csv."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fieldnames = [
        "circuit_name",
        "graph_type",
        "num_qubits",
        "p",
        "backend",
        "pipeline",
        "cz_count",
        "total_depth",
        "depth_2q",
        "est_fidelity",
        "compile_time_ms",
    ]
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows, backend_names):
    """Print average metrics and percentage CZ reductions per backend."""
    for b_name in backend_names:
        print(f"\n=== Ablation Summary on {b_name} (mean over 20 circuits) ===")
        header = (
            f"{'Pipeline':<22} {'Mean CZ':>9} {'CZ vs Base':>11} "
            f"{'Depth':>8} {'2Q Depth':>9} {'Fidelity':>10} {'Time (ms)':>10}"
        )
        print(header)
        print("-" * len(header))

        base_rows = [r for r in rows if r["backend"] == b_name and r["pipeline"] == "Baseline"]
        base_cz = sum(r["cz_count"] for r in base_rows) / len(base_rows)

        for pipe in PIPELINES:
            subset = [r for r in rows if r["backend"] == b_name and r["pipeline"] == pipe]
            n = len(subset)
            mean_cz = sum(r["cz_count"] for r in subset) / n
            mean_depth = sum(r["total_depth"] for r in subset) / n
            mean_2q = sum(r["depth_2q"] for r in subset) / n
            mean_fid = sum(r["est_fidelity"] for r in subset) / n
            mean_ms = sum(r["compile_time_ms"] for r in subset) / n

            delta_pct = ((mean_cz - base_cz) / base_cz) * 100.0
            delta_str = f"{delta_pct:+.1f}%" if pipe != "Baseline" else "0.0%"

            print(
                f"{pipe:<22} "
                f"{mean_cz:>9.2f} "
                f"{delta_str:>11} "
                f"{mean_depth:>8.2f} "
                f"{mean_2q:>9.2f} "
                f"{mean_fid:>10.4f} "
                f"{mean_ms:>10.1f}"
            )


def main():
    workloads = get_workloads()
    backends = [FakeTorino(), FakeMarrakesh()]

    # Step 1: Formal equivalence checks before benchmarking
    run_equivalence_checks(workloads, backends)

    # Step 2: Execute all 120 ablation runs (2 backends x 20 circuits x 3 tiers)
    rows = []
    total_runs = len(backends) * len(workloads) * len(PIPELINES)
    completed = 0

    print(f"Running {total_runs} deterministic transpilation benchmarks...")
    for backend in backends:
        for item in workloads:
            qc = item["circuit"]
            for pipe in PIPELINES:
                transpiled, elapsed_ms = compile_circuit(qc, backend, pipe)
                metrics = measure_metrics(transpiled, backend, elapsed_ms)

                rows.append({
                    "circuit_name": item["name"],
                    "graph_type": item["graph_type"],
                    "num_qubits": item["num_qubits"],
                    "p": item["p"],
                    "backend": backend.name,
                    "pipeline": pipe,
                    **metrics,
                })
                completed += 1

        print(f"  Completed {backend.name} ({completed}/{total_runs} runs)")

    # Step 3: Save CSV and print summary
    save_results_csv(rows, RESULTS_CSV)
    print(f"\nSaved {len(rows)} rows to {RESULTS_CSV}")
    print_summary(rows, [b.name for b in backends])


if __name__ == "__main__":
    main()    