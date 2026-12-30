"""
layout_mapper.py — Step 2 of heavyhex-dag-router (Stage 1: Noise- & Topology-Aware Pre-Routing)

Deterministically maps logical qubits of a QuantumCircuit onto a connected,
low-error, high-degree cluster of physical qubits on an IBM Heavy-Hex processor:
  1. Prunes faulty qubits/couplers (high calibration error) and degree-1 dead ends (2-core).
  2. Evaluates the top 10 cleanest degree-3 hubs as deterministic anchor candidates.
  3. Grows a connected cluster around each hub and applies deterministic 2-opt
     pairwise swap refinement to untangle graph cycles and minimize hop + noise cost.
"""

import math
import networkx as nx
from qiskit.transpiler import Layout

# Calibration thresholds to prune dead/faulty Heron qubits and couplers
MAX_1Q_ERROR = 0.05
MAX_2Q_ERROR = 0.15

# Weight balancing physical hop count against additive noise cost -log(1 - eps)
NOISE_PENALTY = 15.0

# Number of cleanest degree-3 hubs evaluated deterministically
NUM_HUB_CANDIDATES = 10


def build_logical_graph(circuit):
    """Build weighted logical interaction graph G_L = (V_L, E_L) from 2Q gates."""
    G_L = nx.Graph()
    for q in range(circuit.num_qubits):
        G_L.add_node(q)

    for inst in circuit.data:
        if len(inst.qubits) == 2:
            u = circuit.find_bit(inst.qubits[0]).index
            v = circuit.find_bit(inst.qubits[1]).index
            if G_L.has_edge(u, v):
                G_L[u][v]["weight"] += 1
            else:
                G_L.add_edge(u, v, weight=1)

    return G_L


def build_physical_graph(backend):
    """
    Extract undirected coupling graph G_P = (V_P, E_P) annotated with native
    1Q ('sx'/'x') and 2Q ('cz'/'ecr'/'cx') calibration errors from backend.target.
    """
    G_P = nx.Graph()
    for u, v in backend.coupling_map.get_edges():
        G_P.add_edge(int(u), int(v))

    target = backend.target
    op_names = set(target.operation_names)

    # 1. Read single-qubit calibration errors
    q_errors = {}
    for gate_name in ("sx", "x"):
        if gate_name in op_names:
            for qargs, props in target[gate_name].items():
                if len(qargs) == 1 and props is not None and props.error is not None:
                    q = int(qargs[0])
                    q_errors.setdefault(q, float(props.error))

    q_vals = sorted(q_errors.values())
    fallback_1q = q_vals[len(q_vals) // 2] if q_vals else 0.001
    for q in G_P.nodes():
        G_P.nodes[q]["q_error"] = min(max(q_errors.get(q, fallback_1q), 1e-6), 0.999999)

    # 2. Read native two-qubit calibration errors ('cz' on Heron)
    gate_2q = None
    for candidate in ("cz", "ecr", "cx"):
        if candidate in op_names:
            gate_2q = candidate
            break

    edge_errors = {}
    if gate_2q is not None:
        for qargs, props in target[gate_2q].items():
            if len(qargs) != 2 or props is None or props.error is None:
                continue
            u, v = int(qargs[0]), int(qargs[1])
            key = (u, v) if u < v else (v, u)
            edge_errors.setdefault(key, []).append(float(props.error))

    e_vals = sorted(sum(v) / len(v) for v in edge_errors.values())
    fallback_2q = e_vals[len(e_vals) // 2] if e_vals else 0.01

    for u, v in G_P.edges():
        key = (u, v) if u < v else (v, u)
        eps = sum(edge_errors[key]) / len(edge_errors[key]) if key in edge_errors else fallback_2q
        eps = min(max(eps, 1e-6), 0.999999)
        G_P[u][v]["error"] = eps
        G_P[u][v]["weight"] = -math.log(1.0 - eps)

    return G_P


def prune_dead_ends(G_P, min_required_nodes):
    """
    Remove faulty qubits/couplers (e.g., eps = 1.0) and prune degree-1 dead ends
    via the 2-core of the largest clean connected component.
    """
    clean = nx.Graph()
    for q, data in G_P.nodes(data=True):
        if data["q_error"] < MAX_1Q_ERROR:
            clean.add_node(q, **data)

    for u, v, data in G_P.edges(data=True):
        if u in clean and v in clean and data["error"] < MAX_2Q_ERROR:
            clean.add_edge(u, v, **data)

    # Extract largest connected component of clean graph, then its 2-core
    if clean.number_of_nodes() >= min_required_nodes:
        lcc_nodes = max(nx.connected_components(clean), key=len)
        clean_lcc = clean.subgraph(lcc_nodes).copy()
        core = nx.k_core(clean_lcc, k=2)
        if core.number_of_nodes() >= min_required_nodes:
            core_lcc = max(nx.connected_components(core), key=len)
            if len(core_lcc) >= min_required_nodes:
                return core.subgraph(core_lcc).copy()
        if clean_lcc.number_of_nodes() >= min_required_nodes:
            return clean_lcc

    # Fallback: topological 2-core of full G_P
    core = nx.k_core(G_P, k=2)
    return core if core.number_of_nodes() >= min_required_nodes else G_P


def compute_weighted_degrees(G_L):
    """Return {logical_q: sum of incident two-qubit gate weights}."""
    weighted_deg = {}
    for u in G_L.nodes():
        weighted_deg[u] = sum(data["weight"] for _, _, data in G_L.edges(u, data=True))
    return weighted_deg


def rank_clean_hubs(pruned_G_P, top_k=NUM_HUB_CANDIDATES):
    """
    Rank degree-3 hubs in pruned_G_P by lowest local error (qubit error +
    average incident CZ error) and return the top_k deterministic anchors.
    """
    hubs = [p for p in pruned_G_P.nodes() if pruned_G_P.degree(p) == 3]
    if not hubs:
        hubs = list(pruned_G_P.nodes())

    scored = []
    for p in hubs:
        edge_errs = [pruned_G_P[p][nb]["error"] for nb in pruned_G_P.neighbors(p)]
        avg_edge_err = sum(edge_errs) / len(edge_errs) if edge_errs else 0.01
        local_err = pruned_G_P.nodes[p]["q_error"] + avg_edge_err
        scored.append((local_err, p))

    scored.sort()
    return [p for _, p in scored[:top_k]]


def pick_next_logical(G_L, mapping, weighted_deg):
    """Pick unplaced logical qubit with strongest connection to already-placed qubits."""
    best_q = None
    best_key = None

    for u in G_L.nodes():
        if u in mapping:
            continue
        placed_weight = sum(
            G_L[u][nb]["weight"] for nb in G_L.neighbors(u) if nb in mapping
        )
        key = (-placed_weight, -weighted_deg[u], u)
        if best_key is None or key < best_key:
            best_key = key
            best_q = u

    return best_q


def pick_best_physical(logical_q, G_L, pruned_G_P, mapping, dist):
    """
    Pick the best unmapped frontier physical qubit minimizing weighted hop
    distance, preferring degree-3 hubs and lower-error physical qubits.
    """
    used_physical = set(mapping.values())
    frontier = set()
    for p in used_physical:
        for nb in pruned_G_P.neighbors(p):
            if nb not in used_physical:
                frontier.add(nb)

    if not frontier:
        frontier = set(pruned_G_P.nodes()) - used_physical

    placed_neighbors = [
        (nb, G_L[logical_q][nb]["weight"])
        for nb in G_L.neighbors(logical_q)
        if nb in mapping
    ]

    best_p = None
    best_key = None

    for p in frontier:
        comm_cost = sum(w * dist[p][mapping[nb]] for nb, w in placed_neighbors)
        cluster_dist = sum(dist[p][used_p] for used_p in used_physical)
        local_err = pruned_G_P.nodes[p]["q_error"] + min(
            pruned_G_P[p][nb]["error"]
            for nb in pruned_G_P.neighbors(p)
            if nb in used_physical
        ) if any(nb in used_physical for nb in pruned_G_P.neighbors(p)) else 0.01

        key = (comm_cost, -pruned_G_P.degree(p), cluster_dist, local_err, p)
        if best_key is None or key < best_key:
            best_key = key
            best_p = p

    return best_p


def mapping_cost(mapping, G_L, dist, noise_dist, pruned_G_P):
    """Combined deterministic score: weighted hop distance + scaled noise cost."""
    total_hops = 0.0
    total_noise = 0.0
    for u, v, data in G_L.edges(data=True):
        w = data["weight"]
        pu, pv = mapping[u], mapping[v]
        total_hops += w * dist[pu][pv]
        total_noise += w * noise_dist[pu][pv]

    q_err = sum(pruned_G_P.nodes[p]["q_error"] for p in mapping.values())
    return total_hops + NOISE_PENALTY * (total_noise + q_err)


def refine_mapping_2opt(mapping, G_L, dist, noise_dist, pruned_G_P):
    """
    Deterministic 2-opt swap refinement: repeatedly swaps pairs of logical
    qubits inside the placed cluster whenever doing so strictly reduces cost.
    """
    logicals = sorted(mapping.keys())
    best_cost = mapping_cost(mapping, G_L, dist, noise_dist, pruned_G_P)

    improved = True
    while improved:
        improved = False
        for i in range(len(logicals)):
            for j in range(i + 1, len(logicals)):
                u, v = logicals[i], logicals[j]
                mapping[u], mapping[v] = mapping[v], mapping[u]
                new_cost = mapping_cost(mapping, G_L, dist, noise_dist, pruned_G_P)
                if new_cost < best_cost - 1e-9:
                    best_cost = new_cost
                    improved = True
                else:
                    mapping[u], mapping[v] = mapping[v], mapping[u]

    return mapping, best_cost


def map_layout(circuit, backend):
    """
    Stage 1 main entry point: build a deterministic, noise-aware Heavy-Hex
    Qiskit Layout and return (layout, {logical_idx: physical_idx}).
    """
    G_L = build_logical_graph(circuit)
    G_P = build_physical_graph(backend)
    pruned_G_P = prune_dead_ends(G_P, circuit.num_qubits)

    # Precompute hop distances on the clean 2-core
    dist = dict(nx.all_pairs_shortest_path_length(pruned_G_P))
    weighted_deg = compute_weighted_degrees(G_L)
    start_logical = min(G_L.nodes(), key=lambda u: (-weighted_deg[u], u))

    best_mapping = None
    best_cost = None

    # Deterministically test the top cleanest degree-3 hubs
    for anchor_hub in rank_clean_hubs(pruned_G_P, top_k=NUM_HUB_CANDIDATES):
        mapping = {start_logical: anchor_hub}
        while len(mapping) < circuit.num_qubits:
            next_q = pick_next_logical(G_L, mapping, weighted_deg)
            next_p = pick_best_physical(next_q, G_L, pruned_G_P, mapping, dist)
            mapping[next_q] = next_p

        # Compute noise-weighted Dijkstra distances only for the n placed qubits
        noise_dist = {
            p: nx.single_source_dijkstra_path_length(pruned_G_P, p, weight="weight")
            for p in mapping.values()
        }

        # Untangle cycles inside this cluster via deterministic 2-opt swaps
        mapping, cost = refine_mapping_2opt(mapping, G_L, dist, noise_dist, pruned_G_P)

        if best_cost is None or cost < best_cost:
            best_cost = cost
            best_mapping = mapping

    layout = Layout({circuit.qubits[l]: p for l, p in best_mapping.items()})
    return layout, best_mapping


if __name__ == "__main__":
    from qiskit_ibm_runtime.fake_provider import FakeTorino, FakeMarrakesh
    from workloads import get_workloads

    workloads = get_workloads()
    for backend in [FakeTorino(), FakeMarrakesh()]:
        G_P = build_physical_graph(backend)
        core = prune_dead_ends(G_P, 16)
        pruned_count = G_P.number_of_nodes() - core.number_of_nodes()
        dist_full = dict(nx.all_pairs_shortest_path_length(G_P))

        print(f"\n=== Backend: {backend.name} ({G_P.number_of_nodes()} qubits, "
              f"{pruned_count} faulty/dead-end qubits pruned) ===")
        header = (f"{'Circuit':<14} {'Qubits':>6} {'Connected':>10} "
                  f"{'Deg-1 Used':>11} {'Deg-3 Hubs':>11} {'Avg Edge Hops':>14}")
        print(header)
        print("-" * len(header))

        for item in workloads:
            if item["p"] != 1:
                continue
            qc = item["circuit"]
            G_L = build_logical_graph(qc)
            _, mapping = map_layout(qc, backend)

            used_phys = list(mapping.values())
            is_conn = nx.is_connected(G_P.subgraph(used_phys))
            deg1_used = sum(1 for p in used_phys if G_P.degree(p) == 1)
            deg3_used = sum(1 for p in used_phys if G_P.degree(p) == 3)
            avg_hops = sum(dist_full[mapping[u]][mapping[v]] for u, v in G_L.edges()) / G_L.number_of_edges()

            print(
                f"{item['name']:<14} {item['num_qubits']:>6} {str(is_conn):>10} "
                f"{deg1_used:>11} {deg3_used:>11} {avg_hops:>14.2f}"
            )