"""Xây dựng Knowledge Graph (KG) từ tập bộ ba trích xuất qua nhiều văn bản (Mục 2 đề bài).

Chức năng chính:
1. Hợp nhất và loại trùng (deduplicate) toàn bộ bộ ba `(subject, predicate, object)` từ nhiều văn bản.
2. Lưu nguồn gốc (số lần xuất hiện `count` và danh sách `source_ids`) cho mỗi cạnh tri thức.
3. Tính thống kê đồ thị (số đỉnh, số cạnh duy nhất, tỷ lệ trùng lặp, số thành phần liên thông, top thực thể trung tâm).
4. Xuất KG ra JSON (và GraphML nếu cài networkx) + vẽ đồ thị con minh họa cho báo cáo IEEE.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from src.data import load_jsonl
from src.utils import save_json

Triple = Tuple[str, str, str]


def normalize_entity_name(name: str, strip_quotes: bool = False, replace_underscore: bool = False) -> str:
    """Chuẩn hóa nhẹ tên thực thể/giá trị trước khi hợp nhất nút trong đồ thị."""
    text = re.sub(r"\s+", " ", str(name).strip())
    if strip_quotes and len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1].strip()
    if replace_underscore:
        text = text.replace("_", " ")
    return text


def _count_connected_components(nodes: Set[str], edges: Sequence[Dict[str, Any]]) -> Tuple[int, int]:
    """Đếm số thành phần liên thông vô hướng và kích thước thành phần lớn nhất bằng BFS thuần Python."""
    adj: Dict[str, Set[str]] = defaultdict(set)
    for e in edges:
        s, o = e["subject"], e["object"]
        adj[s].add(o)
        adj[o].add(s)

    visited: Set[str] = set()
    num_components = 0
    largest = 0

    for node in nodes:
        if node in visited:
            continue
        num_components += 1
        comp_size = 0
        queue: deque[str] = deque([node])
        visited.add(node)
        while queue:
            cur = queue.popleft()
            comp_size += 1
            for nxt in adj[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        if comp_size > largest:
            largest = comp_size

    return num_components, largest


def build_knowledge_graph(
    records: Sequence[Dict[str, Any]],
    triples_key: Optional[str] = None,
    strip_quotes: bool = False,
    replace_underscore: bool = False,
) -> Dict[str, Any]:
    """Hợp nhất và loại trùng bộ ba từ nhiều văn bản thành 1 Knowledge Graph hoàn chỉnh.

    Tham số:
        records: danh sách bản ghi đọc từ `outputs/predictions/*.jsonl` hoặc `data/processed/*.jsonl`.
        triples_key: tên trường chứa bộ ba (`pred_triples` hoặc `triples`). Nếu None sẽ tự nhận diện.
    """
    raw_triple_count = 0
    # Ánh xạ mỗi bộ ba duy nhất (s, p, o) -> danh sách ID các văn bản chứa bộ ba đó
    edge_sources: Dict[Triple, List[str]] = defaultdict(list)

    for idx, rec in enumerate(records):
        rec_id = str(rec.get("id", f"doc_{idx:05d}"))
        if triples_key is not None:
            triples = rec.get(triples_key, [])
        else:
            triples = rec.get("pred_triples") if "pred_triples" in rec else rec.get("triples", [])

        if not triples:
            continue

        for t in triples:
            if len(t) != 3:
                continue
            s = normalize_entity_name(t[0], strip_quotes=strip_quotes, replace_underscore=replace_underscore)
            p = str(t[1]).strip()
            o = normalize_entity_name(t[2], strip_quotes=strip_quotes, replace_underscore=replace_underscore)
            if not (s and p and o):
                continue
            raw_triple_count += 1
            edge_sources[(s, p, o)].append(rec_id)

    nodes: Set[str] = set()
    degree: Counter[str] = Counter()
    predicate_counts: Counter[str] = Counter()
    edges: List[Dict[str, Any]] = []

    for (s, p, o), src_ids in sorted(edge_sources.items()):
        nodes.add(s)
        nodes.add(o)
        degree[s] += 1
        degree[o] += 1
        predicate_counts[p] += 1
        unique_srcs = sorted(set(src_ids))
        edges.append(
            {
                "subject": s,
                "predicate": p,
                "object": o,
                "count": len(src_ids),        # Tổng số lần bộ ba xuất hiện trước khi loại trùng
                "doc_freq": len(unique_srcs), # Số văn bản khác nhau cùng nhắc tới bộ ba này
                "source_ids": unique_srcs,
            }
        )

    unique_triple_count = len(edges)
    duplicates_removed = raw_triple_count - unique_triple_count
    dup_rate = (duplicates_removed / raw_triple_count) if raw_triple_count > 0 else 0.0
    num_components, largest_component = _count_connected_components(nodes, edges)

    stats = {
        "num_documents": len(records),
        "raw_triple_count": raw_triple_count,
        "unique_triple_count": unique_triple_count,
        "duplicates_removed": duplicates_removed,
        "duplicate_rate": round(dup_rate, 6),
        "num_nodes": len(nodes),
        "num_unique_predicates": len(predicate_counts),
        "num_connected_components": num_components,
        "largest_component_size": largest_component,
        "top_hub_entities": [{"entity": ent, "degree": deg} for ent, deg in degree.most_common(10)],
        "top_predicates": [{"predicate": pred, "count": cnt} for pred, cnt in predicate_counts.most_common(10)],
    }

    return {
        "stats": stats,
        "nodes": sorted(nodes),
        "edges": edges,
    }


def export_kg(
    kg_data: Dict[str, Any],
    out_dir: Path | str = Path("results/kg_samples"),
    name: str = "merged_kg",
) -> Dict[str, Path]:
    """Xuất đồ thị tri thức ra file JSON (và GraphML nếu đã cài networkx)."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    exported: Dict[str, Path] = {}

    json_path = save_json(kg_data, out_path / f"{name}.json")
    exported["json"] = json_path

    # Xuất thêm định dạng GraphML chuẩn để mở được bằng Gephi / Cytoscape / NetworkX
    try:
        import networkx as nx

        graph = nx.MultiDiGraph()
        for node in kg_data["nodes"]:
            graph.add_node(node)
        for edge in kg_data["edges"]:
            graph.add_edge(
                edge["subject"],
                edge["object"],
                predicate=edge["predicate"],
                count=int(edge["count"]),
                doc_freq=int(edge["doc_freq"]),
            )
        graphml_path = out_path / f"{name}.graphml"
        nx.write_graphml(graph, graphml_path)
        exported["graphml"] = graphml_path
    except ImportError:
        pass

    return exported


def visualize_kg_subgraph(
    kg_data: Dict[str, Any],
    save_path: Path | str,
    center_entity: Optional[str] = None,
    max_edges: int = 20,
) -> Optional[Path]:
    """Vẽ một đồ thị con (subgraph) trực quan quanh thực thể trung tâm để đưa vào báo cáo IEEE."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import networkx as nx
    except ImportError:
        print("[kg] Chưa cài networkx/matplotlib -> bỏ qua bước vẽ đồ thị KG.")
        return None

    edges = kg_data.get("edges", [])
    if not edges:
        return None

    # Mặc định chọn thực thể có bậc lớn nhất (hub entity) làm tâm đồ thị con
    if center_entity is None:
        hubs = kg_data.get("stats", {}).get("top_hub_entities", [])
        center_entity = hubs[0]["entity"] if hubs else edges[0]["subject"]

    # Lọc các cạnh kề trực tiếp với thực thể trung tâm (bán kính 1-hop), sau đó mở rộng nếu còn chỗ
    selected = [e for e in edges if e["subject"] == center_entity or e["object"] == center_entity]
    if len(selected) < max_edges:
        neighbors = {e["subject"] for e in selected} | {e["object"] for e in selected}
        for e in edges:
            if len(selected) >= max_edges:
                break
            if e not in selected and (e["subject"] in neighbors or e["object"] in neighbors):
                selected.append(e)
    selected = selected[:max_edges]

    graph = nx.DiGraph()
    edge_labels: Dict[Tuple[str, str], str] = {}
    for e in selected:
        s, p, o = e["subject"], e["predicate"], e["object"]
        graph.add_edge(s, o)
        # Nếu giữa cùng cặp (s, o) có nhiều quan hệ -> ghép nhãn bằng dấu phẩy
        if (s, o) in edge_labels:
            edge_labels[(s, o)] += f", {p}"
        else:
            edge_labels[(s, o)] = p

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 7))
    pos = nx.spring_layout(graph, seed=42, k=1.4)
    node_colors = ["#ff9f43" if n == center_entity else "#54a0ff" for n in graph.nodes()]

    nx.draw_networkx_nodes(graph, pos, node_color=node_colors, node_size=1400, alpha=0.9)
    nx.draw_networkx_labels(graph, pos, font_size=8, font_weight="bold")
    nx.draw_networkx_edges(graph, pos, arrows=True, arrowstyle="-|>", arrowsize=14, edge_color="#576574")
    nx.draw_networkx_edge_labels(graph, pos, edge_labels=edge_labels, font_size=7, font_color="#222f3e")

    plt.title(f"Knowledge Graph Subgraph (Center: {center_entity})")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path


def build_and_export_from_jsonl(
    jsonl_path: Path | str,
    out_dir: Path | str = Path("results/kg_samples"),
    name: Optional[str] = None,
    visualize: bool = False,
) -> Dict[str, Any]:
    """Tiện ích đọc trực tiếp file JSONL dự đoán/đáp án, dựng KG và xuất file kết quả."""
    records = load_jsonl(jsonl_path)
    kg_name = name or f"{Path(jsonl_path).stem}_kg"
    kg_data = build_knowledge_graph(records)
    exported = export_kg(kg_data, out_dir=out_dir, name=kg_name)

    if visualize:
        fig_path = Path(out_dir) / f"{kg_name}_subgraph.png"
        vis = visualize_kg_subgraph(kg_data, save_path=fig_path)
        if vis is not None:
            exported["figure"] = vis

    s = kg_data["stats"]
    print(
        f"[kg] {kg_name}: docs={s['num_documents']} | raw_triples={s['raw_triple_count']} -> "
        f"unique={s['unique_triple_count']} (removed {s['duplicates_removed']} dups, {s['duplicate_rate']*100:.1f}%) | "
        f"nodes={s['num_nodes']} | components={s['num_connected_components']}"
    )
    return {"stats": s, "exported": {k: str(v) for k, v in exported.items()}}
