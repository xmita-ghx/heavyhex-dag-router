"""
workloads.py — Step 1 of heavyhex-dag-router

Generates a deterministic benchmark suite of 20 MaxCut QAOA circuits:
  - 12 circuits on 3-regular graphs (n = 6, 8, 10, 12, 14, 16; p = 1, 2)
  -  8 circuits on Erdos-Renyi graphs with p_edge = 0.35 (n = 6, 8, 12, 16; p = 1, 2)

Every circuit uses fixed, bound non-Clifford angles and NO measurements so
Step 4 (benchmark.py) can directly verify exact unitary equivalence on n <= 10.
"""

import networkx as nx
from qiskit import QuantumCircuit

# Fixed random seed for full experimental reproducibility
BASE_SEED = 42

# Fixed bound QAOA angles for layers p=1 and p=2.
# Using concrete non-Clifford floats ensures gates never cancel out trivially
# and allows Operator(qc) equivalence checks without extra parameter binding.
GAMMAS = [0.7, 1.1]
BETAS = [0.4, 0.8]


def make_connected_3regular_graph(num_nodes, seed):
    """Build a connected 3-regular graph deterministically."""
    attempt_seed = seed
    while True:
        graph = nx.random_regular_graph(d=3, n=num_nodes, seed=attempt_seed)
        if nx.is_connected(graph):
            return graph
        attempt_seed += 1


def make_connected_er_graph(num_nodes, edge_prob, seed):
    """Build a connected Erdos-Renyi random graph deterministically."""
    attempt_seed = seed
    while True:
        graph = nx.erdos_renyi_graph(n=num_nodes, p=edge_prob, seed=attempt_seed)
        if nx.is_connected(graph):
            return graph
        attempt_seed += 1


def build_maxcut_qaoa_circuit(graph, p):
    """
    Convert a NetworkX graph into a p-layer MaxCut QAOA QuantumCircuit.

    Each layer contains:
      1. Phase separator: one RZZ(2 * gamma) gate per graph edge (u, v).
         All RZZ gates within one layer mutually commute.
      2. Mixer: one RX(2 * beta) gate on every qubit.
         Because RX does not commute with RZZ, it naturally separates
         contiguous RZZ blocks in Qiskit's DAGCircuit.
    """
    num_qubits = graph.number_of_nodes()
    qc = QuantumCircuit(num_qubits)

    # Prepare uniform superposition |+>^n
    for q in range(num_qubits):
        qc.h(q)

    # Sort edges so the initial gate order is 100% deterministic
    edges = sorted(graph.edges())

    # Apply p alternating layers of RZZ (cost) and RX (mixer)
    for layer in range(p):
        gamma = GAMMAS[layer]
        beta = BETAS[layer]

        # Cost / phase-separator block (mutually commuting two-qubit gates)
        for u, v in edges:
            qc.rzz(2.0 * gamma, u, v)

        # Mixer block (single-qubit rotations on every qubit)
        for q in range(num_qubits):
            qc.rx(2.0 * beta, q)

    # No measurements here so benchmark.py can run Operator.equiv() on n <= 10
    return qc


def get_workloads():
    """
    Return the full list of 20 MaxCut QAOA benchmark workloads.

    Each item is a plain dict containing metadata, the NetworkX graph,
    the Qiskit QuantumCircuit, and the total RZZ gate count.
    """
    workloads = []

    # 1. Twelve 3-regular graph workloads (6 sizes x 2 depths = 12)
    reg3_sizes = [6, 8, 10, 12, 14, 16]
    for n in reg3_sizes:
        graph = make_connected_3regular_graph(num_nodes=n, seed=BASE_SEED + n)
        for p in [1, 2]:
            qc = build_maxcut_qaoa_circuit(graph, p)
            workloads.append({
                "name": f"reg3_n{n:02d}_p{p}",
                "graph_type": "3-regular",
                "num_qubits": n,
                "p": p,
                "graph": graph,
                "circuit": qc,
                "rzz_count": qc.count_ops().get("rzz", 0),
            })

    # 2. Eight Erdos-Renyi (p_edge = 0.35) workloads (4 sizes x 2 depths = 8)
    er_sizes = [6, 8, 12, 16]
    for n in er_sizes:
        graph = make_connected_er_graph(num_nodes=n, edge_prob=0.35, seed=BASE_SEED + 100 + n)
        for p in [1, 2]:
            qc = build_maxcut_qaoa_circuit(graph, p)
            workloads.append({
                "name": f"er35_n{n:02d}_p{p}",
                "graph_type": "erdos-renyi",
                "num_qubits": n,
                "p": p,
                "graph": graph,
                "circuit": qc,
                "rzz_count": qc.count_ops().get("rzz", 0),
            })

    return workloads


if __name__ == "__main__":
    suite = get_workloads()

    print(f"Generated {len(suite)} reproducible MaxCut QAOA benchmark circuits:\n")
    header = f"{'Circuit Name':<16} {'Graph Type':<13} {'Qubits':>6} {'Depth p':>8} {'RZZ Gates':>10}"
    print(header)
    print("-" * len(header))

    for item in suite:
        print(
            f"{item['name']:<16} "
            f"{item['graph_type']:<13} "
            f"{item['num_qubits']:>6} "
            f"{item['p']:>8} "
            f"{item['rzz_count']:>10}"
        )