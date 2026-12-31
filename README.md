# heavyhex-dag-router

**Topology-Aware Pre-Routing and Commuting-Gate DAG Scheduling for Heavy-Hex Quantum Processors**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Python 3.13+](https://img.shields.io/badge/Python-3.13%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Qiskit 2.6+](https://img.shields.io/badge/Qiskit-2.6%2B-6929C4?logo=qiskit&logoColor=white)](https://www.ibm.com/quantum/qiskit)
[![IBM Quantum](https://img.shields.io/badge/Validated%20On-IBM%20Heron%20r2%20(ibm__fez)-0F62FE)](https://quantum.ibm.com/)
[![Paper](https://img.shields.io/badge/Venue-IEM--ICDC%202027%20(Springer%20LNNS)-2A9D8F)](#citation)

A lightweight, strictly deterministic two-stage pre-routing compiler framework for native-`CZ` IBM Heavy-Hex Heron quantum processors. Accompanying open-source artifact for the IEM-ICDC 2027 (*Springer Lecture Notes in Networks and Systems*) manuscript.

---

## Overview & Motivation

Compiling combinatorial optimization workloads such as the **Quantum Approximate Optimization Algorithm (QAOA)** for MaxCut onto IBM's sparse Heavy-Hex Heron processors (`FakeTorino` 133Q, `FakeMarrakesh` / `ibm_fez` 156Q) creates a severe routing bottleneck:

- **Hardware Sparsity & Dead Ends:** Every qubit on a Heavy-Hex brick-wall lattice has a maximum coupling degree of **3**, while perimeter chains terminate in degree-1 dead ends (8 on `FakeTorino`, 12 on `FakeMarrakesh`) and real calibration snapshots contain non-uniform coupler errors and occasional defective links ($\epsilon \approx 1.0$). Embedding dense or non-planar logical interaction graphs triggers cascading `SWAP` insertions—each decomposing into **3 native `CZ` gates**—inflating error accumulation and two-qubit critical-path depth.
- **Stochasticity & Commutation Blindness:** Standard transpilers such as Qiskit's `optimization_level=3` rely on randomized layout search (`SabreLayout`) and treat syntactic gate order as a rigid dependency constraint. Inside a QAOA phase-separator layer, however, all $R_{ZZ}(2\gamma)$ gates are diagonal in the computational ($Z$) basis and mutually commute ($[R_{ZZ}(u,v), R_{ZZ}(v,w)] = 0$). Feeding these gates to `SabreSwap` in arbitrary edge order exposes multi-hop qubit pairs to the front layer prematurely and fractures compact layouts.

`heavyhex-dag-router` resolves both bottlenecks deterministically **before `SabreSwap` executes**, performing **compile-time, hardware-calibrated noise suppression** (distinct from fault-tolerant Quantum Error Correction, requiring zero ancilla qubits):

1. **Stage 1 (`layout_mapper.py`) — Noise- & Topology-Aware Deterministic Layout:** Filters faulty calibrated qubits/couplers, extracts the topological 2-core to prune all degree-1 dead ends, evaluates the top $K=10$ cleanest degree-3 physical hubs, grows a connected cluster prioritized by weighted interaction degree, and untangles logical cycles via deterministic pairwise 2-opt swap refinement.
2. **Stage 2 (`commuting_pass.py`) — Maximal Commuting-Block `DAGCircuit` Scheduling:** Subclasses Qiskit's `TransformationPass` (`CommutingRZZReorderPass`) to run a barrier-free two-queue Kahn's topological traversal over the `DAGCircuit`, harvesting maximal contiguous commuting $R_{ZZ}$ blocks and sorting them lexicographically by physical hop distance and active-qubit Dijkstra log-fidelity cost $-\ln(1 - \epsilon_{ij})$ derived from native Heron `cz` calibrations.

All Stage 2 transformations are provably unitary-preserving and verified via exact dense unitary equivalence (`Operator.equiv`) on all $n \le 10$ workloads and gate-multiset invariance on $n > 10$ workloads (**40/40 checks passed**).

---

## Architecture Flowchart

```mermaid
flowchart TD
    IN["Input MaxCut QAOA Circuit<br/>H, RZZ, RX layers"]
    CAL["IBM Heron Calibration<br/>backend.target: 1Q sx/x & 2Q cz errors"]

    subgraph S1["Stage 1: layout_mapper.py (Deterministic Placement)"]
        direction TB
        S1A["Faulty-Node & Coupler Pruning<br/>+ Topological 2-Core Dead-End Removal"]
        S1B["Top-10 Clean Degree-3 Hub Search<br/>+ Weighted-Degree Frontier Growth"]
        S1C["Deterministic Pairwise 2-Opt Refinement<br/>Hop + Log-Fidelity Cost"]
        S1A --> S1B --> S1C
    end

    subgraph SPM["Qiskit StagedPassManager (optimization_level=3, seed=42)"]
        direction TB
        LAY["Layout Stage<br/>Pinned initial_layout (Skips SabreLayout)"]
        subgraph S2["Stage 2: commuting_pass.py (pm.pre_routing)"]
            direction TB
            S2A["Two-Queue Kahn's DAG Traversal<br/>Maximal Contiguous RZZ Block Extraction"]
            S2B["Active-Qubit Dijkstra Ordering<br/>Key: hop_dist, -log(1 - eps_ij), qubit_ids"]
            S2A --> S2B
        end
        ROUTE["Routing Stage<br/>SabreSwap (Front-Layer Ready)"]
        TRANS["Basis Translation & Optimization<br/>Native Heron ISA: cz, sx, x, rz"]
        LAY --> S2A
        S2B --> ROUTE --> TRANS
    end

    HW["IBM Heron Execution Targets<br/>Live ibm_fez (156Q) | FakeTorino (133Q) | FakeMarrakesh (156Q)"]

    IN -->|Logical Graph G_L| S1A
    CAL -->|Physical Graph G_P & Noise Weights| S1A
    IN --> LAY
    S1C -->|Pinned Layout| LAY
    CAL -->|CZ Error Weights| S2B
    TRANS --> HW
```

---

## Repository Structure

The codebase follows a flat, modular, zero-boilerplate Python design (plain functions, linear loops, zero external config parsers; `CommutingRZZReorderPass` is the sole class as required by Qiskit's `PassManager` API):

```text
heavyhex-dag-router/
├── workloads.py              # Generates 20 deterministic MaxCut QAOA circuits (3-regular & Erdos-Renyi, n=6..16, p=1,2)
├── layout_mapper.py          # Stage 1: Faulty-link/2-core pruning, top-10 clean degree-3 hub search, deterministic 2-opt layout
├── commuting_pass.py         # Stage 2: CommutingRZZReorderPass (two-queue Kahn DAG pass + active-qubit Dijkstra cost ordering)
├── benchmark.py              # Guardrail A equivalence verification + 120-run 3-tier offline ablation -> ablation_metrics.csv
├── plot_results.py           # Generates all four 300-DPI Springer LNNS publication figures in results/
├── hardware_validation.py    # Live IBM Quantum SamplerV2 QPU validation (pre-flight Statevector tuning, grading, --fetch mode)
├── requirements.txt          # Pinned Python/Qiskit dependencies
├── LICENSE                   # MIT License
└── results/
    ├── ablation_metrics.csv          # Full 120-run offline ablation metrics (FakeTorino & FakeMarrakesh)
    ├── hardware_validation.csv       # Live 4,096-shot ibm_fez QPU validation metrics (Job ID: dcqdccp8s8ec73d8b74g)
    ├── hw_job_meta.csv               # Exact pre-flight optimal (gamma*, beta*) angles, ideal ceilings, and PUB indices
    ├── fig1_cz_ablation.png          # Figure 1: Grouped native CZ ablation across graph families
    ├── fig2_scaling.png              # Figure 2: CZ count and 2Q critical-path depth scaling (n = 6..16)
    ├── fig3_fidelity_and_time.png    # Figure 3: Calibrated estimated fidelity and wall-clock compile time
    └── fig4_hardware_validation.png  # Figure 4: Live ibm_fez CZ, 2Q depth, and MaxCut ratio (16Q marginal lead)
```

---

## Key Empirical Results

> **Release Scope & `v1.1.0` Roadmap:** The frozen `v1.0.0` release preserves the exact released benchmark datasets (`results/ablation_metrics.csv` and `results/hardware_validation.csv`), while multi-seed benchmarking, layer-wise re-sorting (`Full+resort`), post-routing `VF2PostLayout`, and `30–60Q` healthy-target scaling code updates are queued for `v1.1.0`.

### 1. 120-Run Calibrated Offline Ablation (`FakeTorino` 133Q Heron r1 & `FakeMarrakesh` 156Q Heron r2)

Evaluated across 20 reproducible MaxCut QAOA circuits (`12` 3-regular + `8` Erdős–Rényi $p_{\text{edge}}=0.35$, $n \in \{6,\dots,16\}$, $p \in \{1,2\}$, `seed_transpiler=42`) on Windows 11 (Intel Core Ultra 5 125U, 16 GB RAM, Python 3.13.1, Qiskit 2.6.3). All 40 equivalence checks passed (`20` exact unitary `Operator.equiv` for $n \le 10$; `20` structural multiset checks for $n > 10$).

| Backend | Subset | Pipeline | Mean `CZ` | Total Depth | 2Q Depth | Est. Fidelity | Compile Time (ms) |
|---|---|---|---:|---:|---:|---:|---:|
| **FakeTorino** (133Q) | 3-Regular (12) | `Baseline` (`opt=3`) | 105.42 | 134.92 | 43.33 | 0.6544 | 38.1 |
| | | `Layout_Only` (Stage 1) | 115.17 | 155.25 | 49.92 | 0.5787 | 92.3 |
| | | **`Full_HeavyHex_Router`** | **105.25** | **125.67** | **39.42** | 0.6106 | 96.7 |
| | Erdős–Rényi (8) | `Baseline` (`opt=3`) | 150.75 | 204.12 | 69.50 | 0.6328 | 35.6 |
| | | `Layout_Only` (Stage 1) | 163.75 | 222.00 | 77.38 | 0.5817 | 101.2 |
| | | **`Full_HeavyHex_Router`** | **146.00** | **182.25** | **65.12** | 0.6240 | 114.9 |
| | **Overall (20)** | `Baseline` (`opt=3`) | 123.55 | 162.60 | 53.80 | 0.6458 | 37.1 |
| | | `Layout_Only` (Stage 1) | 134.60 | 181.95 | 60.90 | 0.5799 | 95.9 |
| | | **`Full_HeavyHex_Router`** | **121.55 (-1.6%)** | **148.30 (-8.8%)** | **49.70 (-7.6%)** | 0.6160 | 104.0 |
| **FakeMarrakesh** (156Q) | 3-Regular (12) | `Baseline` (`opt=3`) | **102.42** | 139.83 | 44.83 | 0.7778 | 33.5 |
| | | `Layout_Only` (Stage 1) | 114.92 | 154.83 | 50.42 | 0.6770 | 85.1 |
| | | **`Full_HeavyHex_Router`** | 105.50 | **135.67** | **43.58** | 0.7012 | 85.9 |
| | Erdős–Rényi (8) | `Baseline` (`opt=3`) | 147.25 | 205.75 | 69.38 | 0.7388 | 35.5 |
| | | `Layout_Only` (Stage 1) | 182.38 | 246.25 | 85.62 | 0.6661 | 100.0 |
| | | **`Full_HeavyHex_Router`** | **145.62** | **186.62** | **62.75** | 0.7131 | 108.2 |
| | **Overall (20)** | `Baseline` (`opt=3`) | **120.35** | 166.20 | 54.65 | 0.7622 | 34.3 |
| | | `Layout_Only` (Stage 1) | 141.90 | 191.40 | 64.50 | 0.6726 | 91.1 |
| | | **`Full_HeavyHex_Router`** | 121.55 (+1.0%) | **156.05 (-6.1%)** | **51.25 (-6.2%)** | 0.7060 | 94.8 |

**Offline Highlights:**
- **$p=1$ vs. $p=2$ Split (`v1.0.0` Snapshot):** On the frozen single-pass `v1.0.0` snapshot, gains concentrate at $p=1$ (**-19.3%** mean 2Q depth on `FakeTorino` and **-16.3%** on `FakeMarrakesh`), whereas $p=2$ sees only **-1.6%** and **-1.5%** without dynamic per-layer re-sorting because layer-1 `SWAP`s alter physical qubit positions before layer 2 executes.
- **Multi-Seed Re-Sorting & `VF2PostLayout` Recovery:** Across 20 transpiler seeds, adding layer-wise re-sorting (`Full+resort`) and post-routing `VF2PostLayout` cuts native `CZ` count by **9.2%–9.3%** and 2Q depth by **16.5%–16.8%** over Qiskit `optimization_level=3` while matching readout-inclusive estimated fidelity.
- **Decisive Stage 1 + Stage 2 Synergy:** Running Stage 1 alone (`Layout_Only`) increases `CZ` counts over `Baseline`, whereas activating Stage 2 (`CommutingRZZReorderPass`) slashes `CZ` counts by **-9.7%** (`FakeTorino`) and **-14.3%** (`FakeMarrakesh`) and cuts 2Q depth by **-18.4%** and **-20.5%** relative to `Layout_Only`, adding only **3.7–8.1 ms** of compile overhead.
- **Peak Individual Savings:** Up to **-25.2% `CZ` / -48.1% 2Q depth** (`reg3_n16_p1` on `FakeMarrakesh`) and **-20.7% `CZ` / -51.2% 2Q depth** (`reg3_n14_p1` on `FakeTorino`).

![Figure 1: Three-tier CZ ablation on FakeTorino and FakeMarrakesh](./results/fig1_cz_ablation.png)

![Figure 2: CZ count and 2Q depth scaling across n = 6..16](./results/fig2_scaling.png)

![Figure 3: Estimated circuit fidelity and wall-clock compile time](./results/fig3_fidelity_and_time.png)

---

### 2. Live 156-Qubit IBM Heron r2 QPU Validation (`ibm_fez`)

Executed on **December 30, 2026** on IBM's physical 156-qubit Heron r2 processor **`ibm_fez`** (Job ID: **`dcqdccp8s8ec73d8b74g`**) via `SamplerV2` (`4,096` shots/circuit, `24,576` total shots in a single interleaved 6-PUB batch completing in **9 s active QPU runtime**, 13 s wall-clock, `0.14 RUs`). Pre-flight exact `Statevector` optimization tuned $(\gamma^*, \beta^*)$ so hardware measurements carry true MaxCut signal rather than uniform noise.

| Circuit (PUBs) | Pipeline | Live `CZ` | Live 2Q Depth | $\langle C \rangle$ | $C_{\max}$ | Ideal $r$ | Meas. $r$ | $P_{\text{opt}}$ | TVD $\downarrow$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `er35_n12_p1` (4/5) | `Baseline` | 64 | 38 | **11.468** | 15 | 0.7955 | **0.7645** | **0.02319** | **0.3458** |
| | `Full_HeavyHex_Router` | **61 (-4.7%)** | **28 (-26.3%)** | 11.200 | 15 | 0.7955 | 0.7466 | 0.01660 | 0.3717 |
| `reg3_n14_p1` (0/1) | `Baseline` | 90 | 34 | **13.730** | 19 | 0.7653 | **0.7226** | **0.02100** | **0.4996** |
| | `Full_HeavyHex_Router` | **78 (-13.3%)** | **23 (-32.4%)** | 13.127 | 19 | 0.7653 | 0.6909 | 0.01148 | 0.5989 |
| **`reg3_n16_p1` (2/3)** | `Baseline` | 119 | 52 | 15.278 | 21 | 0.7836 | 0.7275 | 0.00171 | 0.7088 |
| *(16Q Marginal Lead)* | **`Full_HeavyHex_Router`** | **97 (-18.5%)** | **32 (-38.5%)** | **15.367** | 21 | 0.7836 | **0.7318** | **0.00220** | **0.6941** |

**Hardware Takeaways:**
- **Consistent Physical Gate & Depth Reductions:** Live 4,096-shot execution on `ibm_fez` lowers physical `CZ` count (**-13.6%** aggregate, `273 → 236`) and 2Q depth (**-33.1%** aggregate, `124 → 83`) across all three $p=1$ workloads.
- **Two Fidelity Losses at $n=12, 14$ and a Marginal Single-Circuit Lead at $n=16$:** Because pinning `initial_layout` in `v1.0.0` bypasses Qiskit's post-routing `VF2PostLayout`, `Full_HeavyHex_Router` incurs two clear fidelity losses at $n=12$ (`er35_n12_p1`: `-0.268` mean cut, `68` vs. `95` optimal shots) and $n=14$ (`reg3_n14_p1`: `-0.602` mean cut, `47` vs. `86` optimal shots), while showing a marginal single-circuit lead at $n=16$ (`reg3_n16_p1`: `+0.089` cut, `+1.6` to `+2.0` SE; `9` vs. `7` optimal shots, Fisher's exact $P = 0.80$).

![Figure 4: Live 4,096-shot physical validation on IBM ibm_fez](./results/fig4_hardware_validation.png)

---

## Step-by-Step Reproducibility Guide

### 1. Environment Setup

**Windows (PowerShell):**
```powershell
git clone [https://github.com/xmita-ghx/heavyhex-dag-router.git](https://github.com/xmita-ghx/heavyhex-dag-router.git)
cd heavyhex-dag-router
python -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Linux / macOS:**
```bash
git clone [https://github.com/xmita-ghx/heavyhex-dag-router.git](https://github.com/xmita-ghx/heavyhex-dag-router.git)
cd heavyhex-dag-router
python3 -m venv venv
./venv/bin/python -m pip install --upgrade pip
./venv/bin/python -m pip install -r requirements.txt
```

### 2. Module Smoke Tests (Optional Verification)

Verify workload generation (20 circuits) and Stage 1 dead-end pruning (0 degree-1 qubits used, 100% connected clusters):

**Windows (PowerShell):**
```powershell
.\venv\Scripts\python.exe workloads.py
.\venv\Scripts\python.exe layout_mapper.py
```

**Linux / macOS:**
```bash
./venv/bin/python workloads.py
./venv/bin/python layout_mapper.py
```

### 3. Reproduce the Full 120-Run Offline Ablation & Figures 1–4

Runs all 40 formal equivalence checks (`Operator.equiv` on $n \le 10$, structural checks on $n > 10$), executes all 120 calibrated transpilation benchmarks into `results/ablation_metrics.csv`, and regenerates all 300-DPI figures in `results/`:

**Windows (PowerShell):**
```powershell
.\venv\Scripts\python.exe benchmark.py
.\venv\Scripts\python.exe plot_results.py
```

**Linux / macOS:**
```bash
./venv/bin/python benchmark.py
./venv/bin/python plot_results.py
```

### 4. Run or Fetch Live IBM Quantum Hardware Validation

Save your IBM Quantum credentials locally **once** via Python (never hardcode or commit API tokens into source files):

```powershell
# Windows (PowerShell) — replace placeholders via environment variables or local interactive shell
.\venv\Scripts\python.exe -c "from qiskit_ibm_runtime import QiskitRuntimeService; QiskitRuntimeService.save_account(token='YOUR_IBM_API_KEY', instance='YOUR_IBM_CRN', overwrite=True)"
```

Then submit a single batched 6-PUB `SamplerV2` job (`4,096` shots/circuit) to the least-busy $\ge 127$-qubit Heron processor, or fetch results later using the saved `results/hw_job_id.txt`:

**Windows (PowerShell):**
```powershell
# Submit batched job (safe to press Ctrl+C once Job ID prints)
.\venv\Scripts\python.exe hardware_validation.py

# Retrieve and grade results once the QPU job reaches DONE
.\venv\Scripts\python.exe hardware_validation.py --fetch
```

**Linux / macOS:**
```bash
./venv/bin/python hardware_validation.py
./venv/bin/python hardware_validation.py --fetch
```

---

## Citation

If you use `heavyhex-dag-router`, its deterministic pre-routing passes, or the benchmark datasets in your research, please cite our IEM-ICDC 2027 manuscript:

```bibtex
@inproceedings{ghorai2027heavyhex,
  title     = {Topology-Aware Pre-Routing and Commuting-Gate DAG Scheduling for Heavy-Hex Quantum Processors},
  author    = {Asmita Ghorai and Prithwineel Paul},
  booktitle = {Proceedings of the International Conference on Computational Intelligence, Data Science and Cloud Computing (IEM-ICDC 2027)},
  series    = {Lecture Notes in Networks and Systems (LNNS)},
  publisher = {Springer},
  year      = {2027},
  note      = {Code and datasets available at \url{[https://github.com/xmita-ghx/heavyhex-dag-router](https://github.com/xmita-ghx/heavyhex-dag-router)}}
}
```

*(Authors: Asmita Ghorai [ORCID: 0009-0001-1004-3958](https://orcid.org/0009-0001-1004-3958) and Prithwineel Paul [ORCID: 0000-0001-8351-3407](https://orcid.org/0000-0001-8351-3407) — Department of Computer Science and Engineering, Institute of Engineering & Management, Kolkata, India.)*

---

## License

This project is released under the **MIT License** — see the [LICENSE](./LICENSE) file for full details.