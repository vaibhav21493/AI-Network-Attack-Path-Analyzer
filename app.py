import heapq
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import streamlit as st


PROJECT_TITLE = "AI Network Attack Path Analyzer"


def create_graph() -> nx.DiGraph:
    """
    Create a directed weighted graph representing an attacker's movement through a network.

    Nodes: devices (attacker, PCs, servers, firewall, database)
    Edges: attack paths (directed), weighted by attack difficulty
    """
    G = nx.DiGraph()

    # Nodes (device role labels are helpful for UI/visualization)
    nodes = {
        "Attacker": "Attacker",
        "PC-1": "PC",
        "PC-2": "PC",
        "PC-3": "PC",
        "Server-App": "Server",
        "Server-Backup": "Server",
        "Firewall": "Firewall",
        "Database-Main": "Database",
    }
    for node, role in nodes.items():
        G.add_node(node, role=role)

    # Edges (u -> v) represent attack steps; weights represent difficulty/cost.
    # vuln labels are optional and used for edge labeling in the visualization.
    edges = [
        ("Attacker", "PC-1", 2, "Phishing + foothold"),
        ("Attacker", "PC-2", 4, "RCE on exposed service"),
        ("Attacker", "Firewall", 5, "Perimeter exploit"),
        ("PC-1", "Server-App", 3, "Credential reuse"),
        ("PC-1", "Server-Backup", 4, "Weak service creds"),
        ("PC-1", "PC-2", 4, "SMB lateral move"),
        ("PC-2", "Firewall", 2, "Auth bypass attempt"),
        ("PC-2", "Server-App", 6, "Path traversal to API"),
        ("PC-2", "Server-Backup", 5, "Malicious scheduled task"),
        ("Firewall", "Server-App", 2, "ACL rule manipulation"),
        ("Firewall", "Server-Backup", 3, "Temporary policy hole"),
        ("Firewall", "PC-3", 3, "Quarantined host access"),
        ("Server-App", "Database-Main", 4, "SQL injection via API"),
        ("Server-Backup", "Database-Main", 1, "Backup DB restore flaw"),
        ("PC-3", "Database-Main", 7, "Credential stuffing"),
        # Extra directed links for realism / alternative routes
        ("Server-App", "PC-3", 2, "Malware pivot from admin console"),
    ]

    for u, v, w, vuln in edges:
        G.add_edge(u, v, weight=float(w), vuln=vuln)

    return G


def _reconstruct_path(prev: Dict[str, Optional[str]], target: str) -> Optional[List[str]]:
    if target not in prev or prev[target] is None:
        return None
    path = [target]
    cur = target
    while prev[cur] is not None:
        cur = prev[cur]  # type: ignore[assignment]
        path.append(cur)
    path.reverse()
    return path


def bfs_path(G: nx.DiGraph, start: str, target: str) -> Optional[List[str]]:
    """BFS for reachability / least number of hops."""
    if start == target:
        return [start]

    visited = set([start])
    prev: Dict[str, Optional[str]] = {start: None}
    queue: List[str] = [start]

    while queue:
        node = queue.pop(0)
        for nbr in sorted(G.successors(node)):
            if nbr in visited:
                continue
            visited.add(nbr)
            prev[nbr] = node
            if nbr == target:
                return _reconstruct_path(prev, target)
            queue.append(nbr)

    return None


def dfs_path(G: nx.DiGraph, start: str, target: str) -> Optional[List[str]]:
    """DFS to find *a* traversal path from start to target."""
    if start == target:
        return [start]

    visited = set()
    prev: Dict[str, Optional[str]] = {start: None}

    def _dfs(node: str) -> bool:
        visited.add(node)
        for nbr in sorted(G.successors(node)):
            if nbr in visited:
                continue
            prev[nbr] = node
            if nbr == target:
                return True
            if _dfs(nbr):
                return True
        return False

    found = _dfs(start)
    if not found:
        return None
    return _reconstruct_path(prev, target)


def dijkstra_path(
    G: nx.DiGraph, start: str, target: str
) -> Tuple[Optional[List[str]], Optional[float]]:
    """Dijkstra to find the least-cost (minimum total weight) path."""
    if start == target:
        return [start], 0.0

    dist: Dict[str, float] = {start: 0.0}
    prev: Dict[str, Optional[str]] = {start: None}
    visited = set()

    heap: List[Tuple[float, str]] = [(0.0, start)]

    while heap:
        cur_dist, node = heapq.heappop(heap)
        if node in visited:
            continue
        visited.add(node)

        if node == target:
            break

        for nbr in G.successors(node):
            w = G.edges[node, nbr].get("weight", 1.0)
            new_dist = cur_dist + float(w)
            if nbr not in dist or new_dist < dist[nbr]:
                dist[nbr] = new_dist
                prev[nbr] = node
                heapq.heappush(heap, (new_dist, nbr))

    if target not in dist:
        return None, None

    path = _reconstruct_path(prev, target)
    if path is None:
        return None, None

    return path, dist[target]


def draw_graph(
    G: nx.DiGraph,
    start: str,
    target: str,
    optimal_path: Optional[List[str]],
    show_edge_labels: bool = False,
) -> None:
    """Render a network visualization into the current Streamlit matplotlib area."""
    plt.clf()
    fig, ax = plt.subplots(figsize=(10, 7))

    # Stable layout so the UI doesn't "jump" on every run.
    pos = nx.spring_layout(G, seed=42)

    # Default style
    optimal_nodes = set(optimal_path) if optimal_path else set()
    node_colors = []
    for n in G.nodes():
        if n == start and n == target:
            node_colors.append("#1f77b4")
        elif n == start:
            node_colors.append("#2ca02c")  # start: green
        elif n == target:
            node_colors.append("#d62728")  # target: red
        elif n in optimal_nodes:
            node_colors.append("#9467bd")  # optimal intermediate node: purple
        else:
            node_colors.append("#bdbdbd")  # others: gray

    # Edge highlighting (optimal path)
    optimal_edges = set()
    if optimal_path and len(optimal_path) >= 2:
        optimal_edges = {(optimal_path[i], optimal_path[i + 1]) for i in range(len(optimal_path) - 1)}

    edge_colors = []
    edge_widths = []
    for u, v in G.edges():
        if (u, v) in optimal_edges:
            edge_colors.append("#ff7f0e")  # optimal: orange
            edge_widths.append(3.5)
        else:
            edge_colors.append("#666666")
            edge_widths.append(1.2)

    # Draw nodes and directed edges
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, ax=ax, node_size=1200)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=10, font_color="black")

    nx.draw_networkx_edges(
        G,
        pos,
        ax=ax,
        arrows=True,
        arrowstyle="-|>",
        arrowsize=18,
        edge_color=edge_colors,
        width=edge_widths,
        connectionstyle="arc3,rad=0.08",
    )

    # Optional vulnerability labels
    if show_edge_labels:
        labels = {(u, v): G.edges[u, v].get("vuln", "") for u, v in G.edges()}
        nx.draw_networkx_edge_labels(G, pos, edge_labels=labels, ax=ax, font_size=8)

    # Always show weights to clarify the cost model.
    weight_labels = {(u, v): str(int(G.edges[u, v]["weight"])) for u, v in G.edges()}
    nx.draw_networkx_edge_labels(
        G,
        pos,
        edge_labels=weight_labels,
        ax=ax,
        font_size=8,
        label_pos=0.55,
        rotate=False,
    )

    ax.set_title("Attack Graph (Directed, Weighted)", fontsize=14)
    ax.axis("off")
    st.pyplot(fig)


def _format_path(path: Optional[List[str]]) -> str:
    if path is None:
        return "No path found"
    return " -> ".join(path)


def _path_cost(G: nx.DiGraph, path: Optional[List[str]]) -> Optional[float]:
    if path is None or len(path) < 2:
        return 0.0
    total = 0.0
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        total += float(G.edges[u, v].get("weight", 1.0))
    return total


def main() -> None:
    st.set_page_config(page_title=PROJECT_TITLE, layout="wide")

    st.title(PROJECT_TITLE)
    st.write(
        "This app models a computer network as a directed weighted graph. "
        "Edges represent attack steps and weights represent attack difficulty."
    )

    G = create_graph()
    node_list = list(G.nodes())

    with st.sidebar:
        st.header("Attack Parameters")
        start_node = st.selectbox("Start node (attacker position)", node_list, index=node_list.index("Attacker") if "Attacker" in node_list else 0)
        target_node = st.selectbox("Target node (desired asset)", node_list, index=node_list.index("Database-Main") if "Database-Main" in node_list else 0)
        show_edge_labels = st.checkbox("Show vulnerability labels on edges", value=False)
        st.caption("Algorithms: BFS (reachability), DFS (traversal), Dijkstra (optimal/least-cost).")

    col1, col2 = st.columns([1, 1])

    with col1:
        if st.button("Find Attack Path", type="primary"):
            bfs = bfs_path(G, start_node, target_node)
            dfs = dfs_path(G, start_node, target_node)
            optimal, cost = dijkstra_path(G, start_node, target_node)

            st.subheader("Results")

            st.markdown("**BFS path (least hops)**")
            st.write(_format_path(bfs))
            bfs_cost = _path_cost(G, bfs)
            if bfs is not None:
                st.caption(f"BFS total cost (not optimized): {bfs_cost:.1f}")

            st.markdown("**DFS traversal path**")
            st.write(_format_path(dfs))
            dfs_cost = _path_cost(G, dfs)
            if dfs is not None:
                st.caption(f"DFS total cost (not optimized): {dfs_cost:.1f}")

            st.markdown("**Optimal attack path (Dijkstra)**")
            st.write(_format_path(optimal))
            if cost is None or optimal is None:
                st.caption("No least-cost path exists between the selected nodes.")
            else:
                st.success(f"Total cost: {cost:.1f}")

            # Store for visualization highlight.
            st.session_state["__optimal_path__"] = optimal
        else:
            # Ensure the key exists for drawing.
            if "__optimal_path__" not in st.session_state:
                st.session_state["__optimal_path__"] = None

    with col2:
        st.subheader("Graph Visualization")
        draw_graph(
            G,
            start=start_node,
            target=target_node,
            optimal_path=st.session_state.get("__optimal_path__"),
            show_edge_labels=show_edge_labels,
        )


if __name__ == "__main__":
    main()

