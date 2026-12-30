"""
commuting_pass.py — Step 3 of heavyhex-dag-router (Stage 2: Commuting-Gate DAG Scheduling)

Implements CommutingRZZReorderPass(TransformationPass), the ONLY class in the
codebase (required by Qiskit's transpiler PassManager API).

Computes hop distances and noise-weighted Dijkstra costs -log(1 - eps_ij)
ONLY for the active physical qubits used by the circuit (fast O(n) sources
instead of all 133/156 chip qubits), then reorders maximal commuting RZZ
blocks in the DAGCircuit so adjacent and lowest-error pairs execute first.
"""

import math
import networkx as nx
from qiskit.dagcircuit import DAGOpNode
from qiskit.transpiler import TransformationPass


def get_two_qubit_gate_name(backend):
    """Detect the backend's native two-qubit gate ('cz' on IBM Heron)."""
    op_names = backend.target.operation_names
    for gate_name in ("cz", "ecr", "cx"):
        if gate_name in op_names:
            return gate_name
    return None


def build_weighted_physical_graph(backend):
    """
    Build the undirected physical coupling graph G_P with noise edge weights:
        w(u, v) = -log(1 - eps_uv)
    extracted from backend.target native two-qubit ('cz') error calibrations.
    """
    G_P = nx.Graph()
    for u, v in backend.coupling_map.get_edges():
        G_P.add_edge(int(u), int(v))

    gate_name = get_two_qubit_gate_name(backend)
    edge_errors = {}

    if gate_name is not None:
        gate_props = backend.target[gate_name]
        for qargs, props in gate_props.items():
            if len(qargs) != 2 or props is None or props.error is None:
                continue
            u, v = int(qargs[0]), int(qargs[1])
            key = (u, v) if u < v else (v, u)
            edge_errors.setdefault(key, []).append(float(props.error))

    all_errs = [sum(vals) / len(vals) for vals in edge_errors.values()]
    fallback_err = sorted(all_errs)[len(all_errs) // 2] if all_errs else 0.01

    for u, v in G_P.edges():
        key = (u, v) if u < v else (v, u)
        eps = sum(edge_errors[key]) / len(edge_errors[key]) if key in edge_errors else fallback_err
        eps = min(max(eps, 1e-6), 0.999999)
        G_P[u][v]["error"] = eps
        G_P[u][v]["weight"] = -math.log(1.0 - eps)

    return G_P


def compute_active_costs(G_P, active_qubits, use_noise_weights=True):
    """
    Compute shortest-path hop distances (and optional noise-weighted Dijkstra
    costs) ONLY from the active physical qubits used by the circuit.
    """
    hop_dist = {}
    noise_dist = {}
    for p in active_qubits:
        hop_dist[p] = nx.single_source_shortest_path_length(G_P, p)
        if use_noise_weights:
            noise_dist[p] = nx.single_source_dijkstra_path_length(G_P, p, weight="weight")
    return hop_dist, noise_dist


def extract_ordered_blocks(dag):
    """
    Two-queue Kahn's topological traversal of DAGCircuit:
      - Emits ready non-RZZ gates (H, RX, etc.) first.
      - Harvests each maximal contiguous block of mutually commuting RZZ gates
        before releasing any newly unlocked non-RZZ gates.
    """
    op_nodes = list(dag.topological_op_nodes())
    in_degree = {node: 0 for node in op_nodes}
    succs = {node: [] for node in op_nodes}

    for node in op_nodes:
        seen = set()
        for next_node in dag.successors(node):
            if isinstance(next_node, DAGOpNode) and next_node not in seen:
                seen.add(next_node)
                succs[node].append(next_node)
                in_degree[next_node] += 1

    other_ready = []
    rzz_ready = []

    for node in op_nodes:
        if in_degree[node] == 0:
            if node.name == "rzz":
                rzz_ready.append(node)
            else:
                other_ready.append(node)

    blocks = []

    while other_ready or rzz_ready:
        if other_ready:
            node = other_ready.pop(0)
            blocks.append(("single", node))

            for nxt in succs[node]:
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    if nxt.name == "rzz":
                        rzz_ready.append(nxt)
                    else:
                        other_ready.append(nxt)
        else:
            rzz_block = []
            while rzz_ready:
                node = rzz_ready.pop(0)
                rzz_block.append(node)

                for nxt in succs[node]:
                    in_degree[nxt] -= 1
                    if in_degree[nxt] == 0:
                        if nxt.name == "rzz":
                            rzz_ready.append(nxt)
                        else:
                            other_ready.append(nxt)

            blocks.append(("rzz_block", rzz_block))

    return blocks


class CommutingRZZReorderPass(TransformationPass):
    """
    Stage 2 Qiskit TransformationPass: reorders maximal commuting RZZ blocks
    by (physical hop distance, noise-weighted Dijkstra cost, physical qubit IDs).
    """

    def __init__(self, backend, initial_mapping=None, use_noise_weights=True):
        super().__init__()
        self.backend = backend
        self.initial_mapping = initial_mapping
        self.use_noise_weights = use_noise_weights
        self.G_P = build_weighted_physical_graph(backend)
        self.hop_dist = {}
        self.noise_dist = {}

    def _get_physical_qubit(self, qubit, qubit_to_idx):
        """Map a DAG Qubit object to its assigned physical qubit index on G_P."""
        if self.initial_mapping is not None:
            return self.initial_mapping[qubit_to_idx[qubit]]

        layout = self.property_set.get("layout")
        if layout is not None and qubit in layout.get_virtual_bits():
            return layout[qubit]

        return qubit_to_idx[qubit]

    def _gate_sort_key(self, node, qubit_to_idx):
        """Sort key: shortest hop distance, lowest noise cost, sorted qubit IDs."""
        p_u = self._get_physical_qubit(node.qargs[0], qubit_to_idx)
        p_v = self._get_physical_qubit(node.qargs[1], qubit_to_idx)
        hops = self.hop_dist[p_u][p_v]
        lo, hi = (p_u, p_v) if p_u < p_v else (p_v, p_u)

        if self.use_noise_weights:
            return (hops, self.noise_dist[p_u][p_v], lo, hi)
        return (hops, lo, hi)

    def run(self, dag):
        """Rebuild the DAGCircuit with each maximal commuting RZZ block reordered."""
        qubit_to_idx = {q: idx for idx, q in enumerate(dag.qubits)}
        blocks = extract_ordered_blocks(dag)

        # Collect only physical qubits touched by RZZ gates for fast Dijkstra
        active_phys = set()
        for kind, payload in blocks:
            if kind == "rzz_block":
                for node in payload:
                    active_phys.add(self._get_physical_qubit(node.qargs[0], qubit_to_idx))
                    active_phys.add(self._get_physical_qubit(node.qargs[1], qubit_to_idx))

        self.hop_dist, self.noise_dist = compute_active_costs(
            self.G_P, active_phys, use_noise_weights=self.use_noise_weights
        )

        new_dag = dag.copy_empty_like()
        for kind, payload in blocks:
            if kind == "single":
                new_dag.apply_operation_back(payload.op, payload.qargs, payload.cargs)
            else:
                reordered = sorted(
                    payload,
                    key=lambda node: self._gate_sort_key(node, qubit_to_idx),
                )
                for node in reordered:
                    new_dag.apply_operation_back(node.op, node.qargs, node.cargs)

        return new_dag


def verify_gate_signature(qc_orig, qc_opt):
    """Lightweight structural check for n > 10 (Guardrail A)."""
    if qc_orig.count_ops() != qc_opt.count_ops():
        return False

    def gate_multiset(qc):
        items = []
        for inst in qc.data:
            q_indices = tuple(sorted(qc.find_bit(q).index for q in inst.qubits))
            params = tuple(round(float(p), 8) for p in inst.operation.params)
            items.append((inst.operation.name, q_indices, params))
        return sorted(items)

    return gate_multiset(qc_orig) == gate_multiset(qc_opt)