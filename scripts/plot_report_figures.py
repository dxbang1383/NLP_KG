"""Tạo bộ biểu đồ 300 DPI chuẩn bài báo IEEE cho cả 4 mô hình (Bài 1 Transformer + Bài 2 LLM).

Đọc trực tiếp từ:
- `outputs/logs/transformer_{base,improved}/train_log.json` (nếu có)
- `results/tables/llm_{sft_base,improved}_train_log.json`
- `results/tables/{transformer_base,transformer_improved,llm_sft_base,llm_improved}_test_eval.json`

Xuất đồng thời sang `results/figures/` và `report/figures/`:
1. `fig1_loss_curves.png`         — Đường Train & Validation Loss Bài 1 (Base vs Improved).
2. `fig2_triple_count_f1.png`     — So sánh 4 mô hình: Micro F1 & Exact-Set theo số bộ ba (1, 2, >=3).
3. `fig3_seen_unseen_domains.png` — So sánh 4 mô hình: Seen vs Unseen & chi tiết 19 domain.
4. `fig4_error_breakdown.png`     — So sánh 4 mô hình trên 6 nhóm lỗi định lượng.
5. `fig6_llm_training.png`        — Đường hội tụ Bài 2: SFT Loss (3 epoch) & DPO Loss / Reward Acc (27 step).
6. `fig7_llm_kg_subgraph.png`     — Subgraph KG tiêu biểu từ LLM Improved (DPO).

Cách chạy:
    python scripts/plot_report_figures.py
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLOR_TB = "#4e79a7"   # Transformer Base
COLOR_TI = "#f28e2b"   # Transformer Improved
COLOR_SFT = "#59a14f"  # LLM SFT
COLOR_DPO = "#d62728"  # LLM Improved (DPO)


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.2,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 300,
        }
    )


def _load_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _save_fig(fig: plt.Figure, filename: str, out_dirs: List[Path]) -> None:
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved {filename}")


def plot_loss_comparison(
    base_log: Optional[Dict[str, Any]],
    imp_log: Optional[Dict[str, Any]],
    out_dirs: List[Path],
) -> None:
    """Hình 1: Loss Bài 1 (chỉ vẽ lại nếu có log Transformer)."""
    if base_log is None and imp_log is None:
        return

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=False)

    ax = axes[0]
    if base_log:
        ep = np.arange(1, len(base_log["train_losses"]) + 1)
        ax.plot(ep, base_log["train_losses"], "-o", color=COLOR_TB, ms=3, lw=1.8, label="Train Loss")
        ax.plot(ep, base_log["val_losses"], "--s", color=COLOR_TI, ms=3, lw=1.8, label="Validation Loss")
        be = int(base_log.get("best_epoch", -1))
        if be > 0:
            ax.axvline(be, color=COLOR_TI, linestyle=":", alpha=0.8)
            ax.scatter(
                [be],
                [base_log["best_val_loss"]],
                color=COLOR_TI,
                s=50,
                zorder=5,
                label=f"Best Val (Ep {be}: {base_log['best_val_loss']:.4f})",
            )
    ax.set_title("(a) Transformer Base (Standard CE, $\\epsilon=0$)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=False)

    ax = axes[1]
    if imp_log:
        ep = np.arange(1, len(imp_log["train_losses"]) + 1)
        ax.plot(ep, imp_log["train_losses"], "-o", color=COLOR_DPO, ms=3, lw=1.8, label="Train Loss")
        ax.plot(ep, imp_log["val_losses"], "--s", color=COLOR_SFT, ms=3, lw=1.8, label="Validation Loss")
        be = int(imp_log.get("best_epoch", -1))
        if be > 0:
            ax.axvline(be, color=COLOR_SFT, linestyle=":", alpha=0.8)
            ax.scatter(
                [be],
                [imp_log["best_val_loss"]],
                color=COLOR_SFT,
                s=50,
                zorder=5,
                label=f"Best Val (Ep {be}: {imp_log['best_val_loss']:.4f})",
            )
        ax.axhline(1.293, color="gray", linestyle="-.", alpha=0.6, lw=1.1, label="Label-Smooth Floor (~1.293)")
    ax.set_title("(b) Transformer Improved (Label-Smoothed CE, $\\epsilon=0.1$)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=False)

    fig.tight_layout()
    _save_fig(fig, "fig1_loss_curves.png", out_dirs)


def plot_llm_training(
    sft_log: Optional[Dict[str, Any]],
    dpo_log: Optional[Dict[str, Any]],
    out_dirs: List[Path],
) -> None:
    """Hình 6: Đường hội tụ Bài 2 — (a) SFT 3 epochs và (b) Reward-Guided DPO 27 optimizer steps."""
    if sft_log is None and dpo_log is None:
        return

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))

    # Panel trái: SFT Loss
    ax = axes[0]
    if sft_log:
        ep = np.arange(1, len(sft_log["train_losses"]) + 1)
        ax.plot(ep, sft_log["train_losses"], "-o", color=COLOR_SFT, ms=5, lw=2.0, label="Train Loss (Completion-only)")
        ax.plot(ep, sft_log["val_losses"], "--s", color=COLOR_TB, ms=5, lw=2.0, label="Validation Loss")
        for x_i, tr_v, va_v in zip(ep, sft_log["train_losses"], sft_log["val_losses"]):
            ax.text(x_i, tr_v - 0.0055, f"{tr_v:.4f}", ha="center", va="top", fontsize=7.8, color=COLOR_SFT)
            ax.text(x_i, va_v + 0.0025, f"{va_v:.4f}", ha="center", va="bottom", fontsize=7.8, color=COLOR_TB)
        ax.set_xticks(ep)
        ax.set_ylim(0, max(sft_log["train_losses"]) * 1.18)
    ax.set_title("(a) LLM SFT (Qwen2.5-1.5B, LoRA r=16)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=False)

    # Panel phải: DPO Loss & Reward Accuracy
    ax = axes[1]
    if dpo_log:
        steps = np.arange(1, len(dpo_log["step_losses"]) + 1)
        l1 = ax.plot(steps, dpo_log["step_losses"], "-o", color=COLOR_DPO, ms=3.2, lw=1.8, label="DPO Loss (left)")
        ax.set_xlabel("Optimizer Step (424 Preference Pairs)")
        ax.set_ylabel("DPO Loss", color=COLOR_DPO)
        ax.tick_params(axis="y", labelcolor=COLOR_DPO)
        ax.grid(True, linestyle="--", alpha=0.35)

        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        accs = [a * 100.0 for a in dpo_log["step_reward_accs"]]
        l2 = ax2.plot(steps, accs, "--s", color=COLOR_TB, ms=3.0, lw=1.7, label="Reward Acc % (right)")
        ax2.set_ylabel("Preference Accuracy (%)", color=COLOR_TB)
        ax2.tick_params(axis="y", labelcolor=COLOR_TB)
        ax2.set_ylim(45, 76)

        lines = l1 + l2
        labels = [ln.get_label() for ln in lines]
        ax.legend(lines, labels, frameon=False, loc="center right")
    ax.set_title("(b) Reward-Guided DPO Alignment Dynamics")

    fig.tight_layout()
    _save_fig(fig, "fig6_llm_training.png", out_dirs)


def plot_triple_count_comparison(
    evals: Dict[str, Dict[str, Any]],
    out_dirs: List[Path],
) -> None:
    """Hình 2: So sánh 4 mô hình theo số bộ ba (1, 2, >=3)."""
    models = [
        ("transformer_base", "Trans. Base", COLOR_TB),
        ("transformer_improved", "Trans. Improved", COLOR_TI),
        ("llm_sft_base", "LLM SFT", COLOR_SFT),
        ("llm_improved", "LLM DPO", COLOR_DPO),
    ]
    models = [m for m in models if m[0] in evals]
    if not models:
        return

    buckets = ["1", "2", ">=3"]
    labels = ["1 Triple\n(n=369)", "2 Triples\n(n=349)", ">=3 Triples\n(n=1,061)"]
    x = np.arange(len(buckets))
    width = 0.19

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0), sharey=True)
    for ax, metric_key, title in [
        (axes[0], "micro_f1", "(a) Full-Triple Micro F1 by Triple Count"),
        (axes[1], "exact_set_acc", "(b) Exact-Set Accuracy by Triple Count"),
    ]:
        offsets = np.linspace(-1.5 * width, 1.5 * width, len(models))
        for (key, lbl, color), off in zip(models, offsets):
            vals = [evals[key]["by_triple_count"][b][metric_key] * 100.0 for b in buckets]
            bars = ax.bar(x + off, vals, width, color=color, label=lbl)
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.8,
                    f"{h:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                )

        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 56)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(frameon=False, ncol=2, loc="upper left")

    axes[0].set_ylabel("Score (%)")
    fig.tight_layout()
    _save_fig(fig, "fig2_triple_count_f1.png", out_dirs)


def plot_seen_unseen_and_domains(
    evals: Dict[str, Dict[str, Any]],
    out_dirs: List[Path],
) -> None:
    """Hình 3: So sánh 4 mô hình trên Seen vs Unseen và chi tiết 19 domain."""
    models = [
        ("transformer_base", "Trans. Base", COLOR_TB),
        ("transformer_improved", "Trans. Improved", COLOR_TI),
        ("llm_sft_base", "LLM SFT", COLOR_SFT),
        ("llm_improved", "LLM DPO", COLOR_DPO),
    ]
    models = [m for m in models if m[0] in evals]
    if not models:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 6.2), gridspec_kw={"width_ratios": [1.0, 1.6]})

    # Panel trái: Seen vs Unseen (4 mô hình)
    ax = axes[0]
    groups = ["seen_domains", "unseen_domains"]
    g_labels = ["Seen Domains\n(16 domains, n=966)", "Unseen Domains\n(3 domains, n=813)"]
    x = np.arange(len(groups))
    width = 0.19
    offsets = np.linspace(-1.5 * width, 1.5 * width, len(models))

    for (key, lbl, color), off in zip(models, offsets):
        vals = [evals[key]["seen_vs_unseen_domains"][g]["micro_f1"] * 100.0 for g in groups]
        bars = ax.bar(x + off, vals, width, color=color, label=lbl)
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.0,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.2,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(g_labels)
    ax.set_ylim(0, 76)
    ax.set_ylabel("Full-Triple Micro F1 (%)")
    ax.set_title("(a) Seen vs. Unseen Domain Generalization")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, loc="upper right")

    # Panel phải: 19 domain (sắp xếp theo LLM DPO)
    ax = axes[1]
    ref_key = "llm_improved" if "llm_improved" in evals else models[-1][0]
    domains = sorted(evals[ref_key]["by_domain"].keys(), key=lambda d: evals[ref_key]["by_domain"][d]["micro_f1"])
    y = np.arange(len(domains))
    h_bar = 0.20
    bar_models = [
        ("transformer_base", "Trans. Base", COLOR_TB),
        ("transformer_improved", "Trans. Improved", COLOR_TI),
        ("llm_sft_base", "LLM SFT", COLOR_SFT),
        ("llm_improved", "LLM DPO", COLOR_DPO),
    ]
    bar_models = [m for m in bar_models if m[0] in evals]
    offsets_y = np.linspace(-1.5 * h_bar, 1.5 * h_bar, len(bar_models))

    for (key, lbl, color), off in zip(bar_models, offsets_y):
        vals = [evals[key]["by_domain"][d]["micro_f1"] * 100.0 for d in domains]
        ax.barh(y + off, vals, height=h_bar, color=color, label=lbl)

    d_labels = [
        f"{d}*" if not evals[ref_key]["by_domain"][d].get("seen_in_train", True) else d
        for d in domains
    ]
    ax.set_yticks(y)
    ax.set_yticklabels(d_labels, fontsize=8.0)
    ax.set_xlim(0, 102)
    ax.set_xlabel("Full-Triple Micro F1 (%)  (* = Unseen Domain)")
    ax.set_title("(b) Per-Domain Micro F1 Across 19 Test Domains")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, loc="lower right")

    fig.tight_layout()
    _save_fig(fig, "fig3_seen_unseen_domains.png", out_dirs)


def plot_error_breakdown(
    evals: Dict[str, Dict[str, Any]],
    out_dirs: List[Path],
) -> None:
    """Hình 4: Phân bố 6 nhóm lỗi trên tập test của cả 4 mô hình."""
    models = [
        ("transformer_base", "Trans. Base", COLOR_TB),
        ("transformer_improved", "Trans. Improved", COLOR_TI),
        ("llm_sft_base", "LLM SFT", COLOR_SFT),
        ("llm_improved", "LLM DPO", COLOR_DPO),
    ]
    models = [m for m in models if m[0] in evals]
    if not models:
        return

    tag_order = [
        ("missing_triples", "Missing Triples"),
        ("hallucination_or_extra", "Hallucination / Extra"),
        ("overlapping_relation_error", "Overlapping Relation"),
        ("wrong_entity", "Wrong Entity"),
        ("wrong_predicate", "Wrong Predicate"),
        ("unparseable", "Unparseable Format"),
    ]
    y = np.arange(len(tag_order))
    fig, ax = plt.subplots(figsize=(8.6, 4.6))

    h = 0.20
    offsets = np.linspace(-1.5 * h, 1.5 * h, len(models))
    for (key, lbl, color), off in zip(models, offsets):
        cnts = [evals[key]["error_summary"]["error_tag_counts"].get(k, 0) for k, _ in tag_order]
        bars = ax.barh(y + off, cnts, height=h, color=color, label=lbl)
        for bar in bars:
            w = bar.get_width()
            if w > 0:
                ax.text(w + 16, bar.get_y() + bar.get_height() / 2, f"{int(w)}", va="center", fontsize=6.8)

    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in tag_order])
    ax.invert_yaxis()
    ax.set_xlim(0, 1860)
    ax.set_xlabel("Number of Test Examples Exhibiting Error (n = 1,779)")
    ax.set_title("Error Taxonomy Breakdown Across All Four Models (WebNLG+ 2020 Test)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, loc="lower right")

    fig.tight_layout()
    _save_fig(fig, "fig4_error_breakdown.png", out_dirs)


def plot_entity_overlap_and_summary(
    evals: Dict[str, Dict[str, Any]],
    out_dirs: List[Path],
) -> None:
    """Hình 8: (a) Tương quan Seen-Entity Overlap vs Micro F1 (16 seen domains); (b) Tổng quan 4 mô hình cấp câu & KG."""
    train_path = Path("data/processed/train.jsonl")
    test_path = Path("data/processed/test.jsonl")
    if not (train_path.exists() and test_path.exists()):
        return
    if "transformer_improved" not in evals or "llm_improved" not in evals:
        return

    from src.data import load_jsonl
    from src.evaluate import safe_div, to_triple_set

    train_recs = load_jsonl(train_path)
    test_recs = load_jsonl(test_path)

    train_entities = set()
    for r in train_recs:
        for s, _, o in r["triples"]:
            train_entities.add(s)
            train_entities.add(o)

    # Tính % bộ ba test có cả (s, o) xuất hiện trong tập train cho từng seen domain
    dom_tot: Dict[str, int] = {}
    dom_seen: Dict[str, int] = {}
    gold_kg_edges = set()
    for r in test_recs:
        d = r.get("domain", "Unknown")
        tset = to_triple_set(r["triples"])
        gold_kg_edges |= tset
        for s, _, o in tset:
            dom_tot[d] = dom_tot.get(d, 0) + 1
            if s in train_entities and o in train_entities:
                dom_seen[d] = dom_seen.get(d, 0) + 1

    seen_domains = [
        d for d, info in evals["llm_improved"]["by_domain"].items()
        if info.get("seen_in_train", True) and dom_tot.get(d, 0) > 0
    ]
    xs = np.array([100.0 * dom_seen.get(d, 0) / dom_tot[d] for d in seen_domains])
    y_ti = np.array([evals["transformer_improved"]["by_domain"][d]["micro_f1"] * 100.0 for d in seen_domains])
    y_dpo = np.array([evals["llm_improved"]["by_domain"][d]["micro_f1"] * 100.0 for d in seen_domains])

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel (a): Scatter Seen-Entity Overlap vs Micro F1
    ax = axes[0]
    ax.plot([0, 100], [0, 100], linestyle=":", color="gray", lw=1.1, alpha=0.7, label="Identity ($y = x$)")
    ax.scatter(xs, y_ti, color=COLOR_TI, s=46, marker="s", zorder=4, label="Trans. Improved (Scratch)")
    ax.scatter(xs, y_dpo, color=COLOR_DPO, s=50, marker="o", zorder=5, label="LLM DPO (Qwen2.5-1.5B)")

    # Đường hồi quy tuyến tính nhẹ cho từng mô hình
    z_ti = np.polyfit(xs, y_ti, 1)
    z_dpo = np.polyfit(xs, y_dpo, 1)
    x_line = np.linspace(0, 100, 100)
    r_ti = np.corrcoef(xs, y_ti)[0, 1]
    r_dpo = np.corrcoef(xs, y_dpo)[0, 1]
    ax.plot(x_line, np.polyval(z_ti, x_line), "--", color=COLOR_TI, lw=1.4, alpha=0.85, label=f"Trans. fit ($r={r_ti:.2f}$)")
    ax.plot(x_line, np.polyval(z_dpo, x_line), "-", color=COLOR_DPO, lw=1.4, alpha=0.85, label=f"LLM DPO fit ($r={r_dpo:.2f}$)")

    annotate_map = {
        "City": (5, -10),
        "CelestialBody": (2, 7),
        "WrittenWork": (5, -10),
        "Airport": (3, 5),
        "Astronaut": (-42, 5),
        "Monument": (-44, 4),
    }
    for d, xv, yv in zip(seen_domains, xs, y_dpo):
        if d in annotate_map:
            dx, dy = annotate_map[d]
            ax.annotate(d, (xv, yv), xytext=(dx, dy), textcoords="offset points", fontsize=7.2, color="#333333")

    ax.set_xlim(-4, 106)
    ax.set_ylim(-4, 104)
    ax.set_xlabel("Test Triples with Seen $(s, o)$ Entities in Train (%)")
    ax.set_ylabel("Full-Triple Micro F1 (%)")
    ax.set_title("(a) Entity Memorization vs. Pretrained Transfer (16 Seen Domains)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=False, loc="lower right", fontsize=7.5)

    # Panel (b): Tổng hợp 4 chỉ số cốt lõi (Sentence-level & KG-level) của 4 mô hình
    ax = axes[1]
    model_specs = [
        ("transformer_base", "Trans. Base", COLOR_TB),
        ("transformer_improved", "Trans. Improved", COLOR_TI),
        ("llm_sft_base", "LLM SFT", COLOR_SFT),
        ("llm_improved", "LLM DPO", COLOR_DPO),
    ]
    model_specs = [m for m in model_specs if m[0] in evals]

    kg_metrics: Dict[str, Dict[str, float]] = {}
    for key, _, _ in model_specs:
        kg_file = Path(f"results/kg_samples/{key}_test_kg.json")
        if kg_file.exists():
            kg = json.loads(kg_file.read_text(encoding="utf-8"))
            pred_edges = {(e["subject"], e["predicate"], e["object"]) for e in kg.get("edges", [])}
            tp = len(gold_kg_edges & pred_edges)
            p = safe_div(tp, len(pred_edges)) * 100.0
            r = safe_div(tp, len(gold_kg_edges)) * 100.0
            f1 = safe_div(2.0 * p * r, p + r)
            kg_metrics[key] = {"kg_f1": f1, "kg_r": r}
        else:
            kg_metrics[key] = {"kg_f1": 0.0, "kg_r": 0.0}

    metric_labels = ["Micro F1\n(Sentence)", "Exact-Set\n(Sentence)", "KG F1\n(Merged)", "KG Recall\n(Merged)"]
    xm = np.arange(len(metric_labels))
    w = 0.19
    offs = np.linspace(-1.5 * w, 1.5 * w, len(model_specs))

    for (key, lbl, color), off in zip(model_specs, offs):
        ov = evals[key]["overall"]
        vals = [
            ov["micro_f1"] * 100.0,
            ov["exact_set_acc"] * 100.0,
            kg_metrics[key]["kg_f1"],
            kg_metrics[key]["kg_r"],
        ]
        bars = ax.bar(xm + off, vals, w, color=color, label=lbl)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.9, f"{h:.1f}", ha="center", va="bottom", fontsize=6.8)

    ax.set_xticks(xm)
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0, 74)
    ax.set_ylabel("Score (%)")
    ax.set_title("(b) End-to-End Progression: Sentence-Level vs. KG-Level")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=7.8)

    fig.tight_layout()
    _save_fig(fig, "fig8_entity_overlap_and_summary.png", out_dirs)


def main() -> None:
    _setup_style()
    out_dirs = [Path("results/figures"), Path("report/figures")]

    base_log = _load_json_if_exists(Path("outputs/logs/transformer_base/train_log.json"))
    imp_log = _load_json_if_exists(Path("outputs/logs/transformer_improved/train_log.json"))
    sft_log = _load_json_if_exists(Path("results/tables/llm_sft_base_train_log.json"))
    dpo_log = _load_json_if_exists(Path("results/tables/llm_improved_train_log.json"))

    evals: Dict[str, Dict[str, Any]] = {}
    for key in ["transformer_base", "transformer_improved", "llm_sft_base", "llm_improved"]:
        ev = _load_json_if_exists(Path(f"results/tables/{key}_test_eval.json"))
        if ev is not None:
            evals[key] = ev

    plot_loss_comparison(base_log, imp_log, out_dirs)
    plot_llm_training(sft_log, dpo_log, out_dirs)
    plot_triple_count_comparison(evals, out_dirs)
    plot_seen_unseen_and_domains(evals, out_dirs)
    plot_error_breakdown(evals, out_dirs)
    plot_entity_overlap_and_summary(evals, out_dirs)

    # Copy KG subgraph của LLM Improved sang report/figures/fig7_llm_kg_subgraph.png
    llm_kg_src = Path("results/kg_samples/llm_improved_test_kg_subgraph.png")
    if llm_kg_src.exists():
        for d in out_dirs:
            d.mkdir(parents=True, exist_ok=True)
            shutil.copy2(llm_kg_src, d / "fig7_llm_kg_subgraph.png")
        print("[plot] Copied fig7_llm_kg_subgraph.png")


if __name__ == "__main__":
    main()
