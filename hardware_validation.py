"""
hardware_validation.py — Step 6 of heavyhex-dag-router (Live IBM Heron r2 QPU Validation)

Submits a single batched SamplerV2 job (6 circuits x 4,096 shots) for our top 3
standout workloads (reg3_n14_p1, reg3_n16_p1, er35_n12_p1) comparing Baseline
(optimization_level=3, seed=42) vs. Full_HeavyHex_Router on live physical IBM
Heron hardware (ibm_fez / ibm_kingston) via QiskitRuntimeService.

Usage (from project root):
  Submit + wait : .\venv\Scripts\python.exe hardware_validation.py
  Fetch later   : .\venv\Scripts\python.exe hardware_validation.py --fetch
"""

import csv
import math
import os
import sys

import numpy as np
from scipy.optimize import minimize
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.transpiler import PassManager, generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler

from workloads import get_workloads
from layout_mapper import map_layout
from commuting_pass import CommutingRZZReorderPass

TARGET_CIRCUITS = ["reg3_n14_p1", "reg3_n16_p1", "er35_n12_p1"]
PIPELINES = ["Baseline", "Full_HeavyHex_Router"]
TRANSPILE_SEED = 42
SHOTS = 4096

JOB_ID_FILE = os.path.join("results", "hw_job_id.txt")
JOB_META_FILE = os.path.join("results", "hw_job_meta.csv")
OUT_CSV = os.path.join("results", "hardware_validation.csv")


def get_target_graphs():
    """Load exact NetworkX graphs for our 3 standout workloads from workloads.py."""
    by_name = {item["name"]: item for item in get_workloads()}
    return [(name, by_name[name]["graph"]) for name in TARGET_CIRCUITS]


def compute_cut_vector(graph):
    """
    Compute exact classical MaxCut value C(x) for every bitstring x in 0..2^n - 1
    using Qiskit's little-endian bit order (logical qubit q -> bit q).
    """
    n = graph.number_of_nodes()
    states = np.arange(1 << n, dtype=np.uint32)
    cuts = np.zeros(1 << n, dtype=np.int32)

    for u, v in graph.edges():
        cuts += ((states >> u) & 1) ^ ((states >> v) & 1)

    return cuts


def build_p1_qaoa_circuit(graph, gamma, beta, add_measurements=False):
    """Build a p=1 MaxCut QAOA circuit matching workloads.py edge ordering."""
    n = graph.number_of_nodes()
    qc = QuantumCircuit(n)

    for q in range(n):
        qc.h(q)

    for u, v in sorted(graph.edges()):
        qc.rzz(2.0 * float(gamma), u, v)

    for q in range(n):
        qc.rx(2.0 * float(beta), q)

    if add_measurements:
        qc.measure_all()

    return qc


def find_optimal_angles(graph, cut_values):
    """
    Pre-flight exact Statevector tuning of (gamma*, beta*) for p=1 QAOA:
      1. Deterministic 8x8 coarse grid search
      2. Nelder-Mead local refinement (40 iterations)
    """
    def neg_expected_cut(params):
        qc = build_p1_qaoa_circuit(graph, params[0], params[1], add_measurements=False)
        probs = Statevector.from_instruction(qc).probabilities()
        return -float(np.dot(probs, cut_values))

    best_val = float("inf")
    best_pt = (0.5, 0.4)

    for g in np.linspace(0.1, math.pi - 0.1, 8):
        for b in np.linspace(0.1, (math.pi / 2.0) - 0.1, 8):
            val = neg_expected_cut((g, b))
            if val < best_val:
                best_val = val
                best_pt = (float(g), float(b))

    res = minimize(
        neg_expected_cut,
        x0=np.array(best_pt, dtype=float),
        method="Nelder-Mead",
        options={"maxiter": 40, "xatol": 1e-3, "fatol": 1e-3},
    )

    gamma_opt = float(res.x[0])
    beta_opt = float(res.x[1])
    ideal_qc = build_p1_qaoa_circuit(graph, gamma_opt, beta_opt, add_measurements=False)
    ideal_probs = Statevector.from_instruction(ideal_qc).probabilities()
    ideal_cut = float(np.dot(ideal_probs, cut_values))

    return gamma_opt, beta_opt, ideal_probs, ideal_cut


def compile_for_hardware(qc, backend, pipeline):
    """Compile one measured circuit under Baseline or Full_HeavyHex_Router."""
    if pipeline == "Baseline":
        pm = generate_preset_pass_manager(
            optimization_level=3,
            backend=backend,
            seed_transpiler=TRANSPILE_SEED,
        )
        return pm.run(qc)

    # Guardrail B: Pin Stage 1 layout and inject Stage 2 at pre_routing
    layout, _ = map_layout(qc, backend)
    pm = generate_preset_pass_manager(
        optimization_level=3,
        backend=backend,
        initial_layout=layout,
        seed_transpiler=TRANSPILE_SEED,
    )
    pm.pre_routing = PassManager([
        CommutingRZZReorderPass(backend=backend, use_noise_weights=True)
    ])
    return pm.run(qc)


def get_circuit_hw_metrics(isa_qc):
    """Return live physical CZ gate count and 2Q critical-path depth."""
    cz_count = int(isa_qc.count_ops().get("cz", 0))
    depth_2q = int(
        isa_qc.depth(
            lambda inst: len(inst.qubits) == 2 and inst.operation.name != "barrier"
        )
    )
    return cz_count, depth_2q


def save_job_metadata(job_id, meta_rows):
    """Persist job_id and compiled PUB metadata immediately upon submission."""
    os.makedirs("results", exist_ok=True)
    with open(JOB_ID_FILE, "w", encoding="utf-8") as f:
        f.write(job_id.strip() + "\n")

    fieldnames = [
        "pub_index",
        "backend",
        "circuit_name",
        "pipeline",
        "cz_count",
        "depth_2q",
        "gamma_opt",
        "beta_opt",
        "ideal_ratio",
    ]
    with open(JOB_META_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(meta_rows)


def grade_and_save_results(result, meta_rows):
    """Score noisy 4,096-shot QPU counts against exact noiseless ground truth."""
    graphs = dict(get_target_graphs())

    # Cache exact classical cuts and ideal Statevector distributions per circuit
    ground_truth = {}
    for row in meta_rows:
        name = row["circuit_name"]
        if name not in ground_truth:
            graph = graphs[name]
            cuts = compute_cut_vector(graph)
            c_max = int(np.max(cuts))
            opt_mask = (cuts == c_max)
            ideal_qc = build_p1_qaoa_circuit(
                graph, float(row["gamma_opt"]), float(row["beta_opt"]), add_measurements=False
            )
            ideal_probs = Statevector.from_instruction(ideal_qc).probabilities()
            ground_truth[name] = (cuts, c_max, opt_mask, ideal_probs)

    output_rows = []
    for row in meta_rows:
        idx = int(row["pub_index"])
        name = row["circuit_name"]
        cuts, c_max, opt_mask, ideal_probs = ground_truth[name]

        pub_res = result[idx]
        if hasattr(pub_res.data, "meas"):
            counts = pub_res.data.meas.get_counts()
        else:
            counts = pub_res.join_data().get_counts()

        total_shots = sum(counts.values())
        p_exp = np.zeros_like(ideal_probs)
        for bitstr, cnt in counts.items():
            clean_bits = bitstr.replace(" ", "")
            p_exp[int(clean_bits, 2)] = cnt / total_shots

        mean_cut = float(np.dot(p_exp, cuts))
        approx_ratio = mean_cut / c_max
        p_opt = float(np.sum(p_exp[opt_mask]))
        tvd = 0.5 * float(np.sum(np.abs(p_exp - ideal_probs)))

        output_rows.append({
            "backend": row["backend"],
            "circuit_name": name,
            "pipeline": row["pipeline"],
            "cz_count": int(row["cz_count"]),
            "depth_2q": int(row["depth_2q"]),
            "mean_cut": round(mean_cut, 4),
            "c_max": c_max,
            "ideal_ratio": round(float(row["ideal_ratio"]), 4),
            "approx_ratio": round(approx_ratio, 4),
            "p_opt": round(p_opt, 6),
            "tvd": round(tvd, 4),
        })

    os.makedirs("results", exist_ok=True)
    fieldnames = [
        "backend",
        "circuit_name",
        "pipeline",
        "cz_count",
        "depth_2q",
        "mean_cut",
        "c_max",
        "ideal_ratio",
        "approx_ratio",
        "p_opt",
        "tvd",
    ]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"\nSaved live QPU validation results to {OUT_CSV}\n")
    header = (
        f"{'Circuit':<12} {'Pipeline':<21} {'CZ':>4} {'2Q':>4} "
        f"{'<C>':>7} {'C_max':>5} {'Ideal':>6} {'Ratio':>6} {'P_opt':>8} {'TVD':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in output_rows:
        print(
            f"{r['circuit_name']:<12} {r['pipeline']:<21} "
            f"{r['cz_count']:>4} {r['depth_2q']:>4} "
            f"{r['mean_cut']:>7.3f} {r['c_max']:>5} "
            f"{r['ideal_ratio']:>6.4f} {r['approx_ratio']:>6.4f} "
            f"{r['p_opt']:>8.5f} {r['tvd']:>7.4f}"
        )


def submit_job():
    """Optimize angles locally, compile 6 paired ISA circuits, and submit 1 batch job."""
    print("Connecting to IBM Quantum Open Plan via QiskitRuntimeService...")
    service = QiskitRuntimeService()
    backend = service.least_busy(
        operational=True,
        simulator=False,
        min_num_qubits=127,
    )
    print(f"Selected live physical Heron backend: {backend.name} ({backend.num_qubits} qubits)\n")

    pubs = []
    meta_rows = []
    pub_idx = 0

    for name, graph in get_target_graphs():
        cuts = compute_cut_vector(graph)
        c_max = int(np.max(cuts))
        print(f"Pre-flight angle optimization for {name} (n={graph.number_of_nodes()}, C_max={c_max})...")
        gamma_opt, beta_opt, _, ideal_cut = find_optimal_angles(graph, cuts)
        ideal_ratio = ideal_cut / c_max
        print(
            f"  Optimal angles: gamma*={gamma_opt:.4f}, beta*={beta_opt:.4f} "
            f"| Ideal <C>={ideal_cut:.3f} (ideal ratio={ideal_ratio:.4f})"
        )

        qc_measured = build_p1_qaoa_circuit(graph, gamma_opt, beta_opt, add_measurements=True)

        for pipe in PIPELINES:
            isa_qc = compile_for_hardware(qc_measured, backend, pipe)
            cz_count, depth_2q = get_circuit_hw_metrics(isa_qc)
            print(f"  Compiled {pipe:<21} -> live CZ={cz_count:3d}, 2Q Depth={depth_2q:2d}")

            pubs.append(isa_qc)
            meta_rows.append({
                "pub_index": pub_idx,
                "backend": backend.name,
                "circuit_name": name,
                "pipeline": pipe,
                "cz_count": cz_count,
                "depth_2q": depth_2q,
                "gamma_opt": round(gamma_opt, 6),
                "beta_opt": round(beta_opt, 6),
                "ideal_ratio": round(ideal_ratio, 6),
            })
            pub_idx += 1

    print(f"\nSubmitting 1 batched SamplerV2 job ({len(pubs)} circuits x {SHOTS} shots)...")
    sampler = Sampler(mode=backend)
    job = sampler.run(pubs, shots=SHOTS)
    job_id = job.job_id()

    # Persist job_id + metadata immediately so queue delays or Ctrl+C never lose data
    save_job_metadata(job_id, meta_rows)
    print(f"Job submitted successfully! Job ID: {job_id}")
    print(f"Saved Job ID to {JOB_ID_FILE} and PUB metadata to {JOB_META_FILE}.")
    print("Waiting for live QPU execution (safe to press Ctrl+C and run --fetch later)...")

    try:
        result = job.result()
        grade_and_save_results(result, meta_rows)
    except KeyboardInterrupt:
        print(
            f"\nDetached cleanly. Job {job_id} is still running on {backend.name}.\n"
            r"Retrieve results later with: .\venv\Scripts\python.exe hardware_validation.py --fetch"
        )


def fetch_job():
    """Retrieve a previously submitted live QPU job and save graded metrics."""
    if not os.path.exists(JOB_ID_FILE) or not os.path.exists(JOB_META_FILE):
        print("Error: Missing results/hw_job_id.txt or results/hw_job_meta.csv. Submit a job first.")
        return

    with open(JOB_ID_FILE, "r", encoding="utf-8") as f:
        job_id = f.read().strip()

    with open(JOB_META_FILE, "r", encoding="utf-8") as f:
        meta_rows = list(csv.DictReader(f))

    service = QiskitRuntimeService()
    job = service.job(job_id)
    status = str(job.status())
    print(f"Job ID: {job_id} | Backend: {meta_rows[0]['backend']} | Status: {status}")

    if "DONE" not in status.upper():
        print("Job is not finished yet. Re-run with --fetch once status reaches DONE.")
        return

    result = job.result()
    grade_and_save_results(result, meta_rows)


if __name__ == "__main__":
    if "--fetch" in sys.argv:
        fetch_job()
    else:
        submit_job()