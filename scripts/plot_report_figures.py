"""Tạo bộ biểu đồ 300 DPI chuẩn bài báo IEEE từ file JSON kết quả thực nghiệm.

Đọc trực tiếp từ:
- `outputs/logs/transformer_{base,improved}/train_log.json`
- `results/tables/transformer_{base,improved}_test_eval.json`

Xuất đồng thời sang `results/figures/` và `report/figures/`:
1. `fig1_loss_curves.png`         — Đường Train & Validation Loss (Base vs Improved) kèm mốc best epoch.
2. `fig2_triple_count_f1.png`     — So sánh Micro F1 & Exact-set theo độ khó (1, 2, >=3 bộ ba).
3. `fig3_seen_unseen_domains.png` — So sánh hiệu năng trên Seen (16 domain) vs Unseen (3 domain mới) & chi tiết 19 domain.
4. `fig4_error_breakdown.png`     — So sánh phân bố 6 nhóm lỗi giữa Base và Improved.

Cách chạy:
    python scripts/plot_report_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLOR_BASE = "#1f77b4"
COLOR_IMP = "#d62728"
COLOR_SEEN = "#2ca02c"
COLOR_UNSEEN = "#ff7f0e"


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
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
    """Hình 1: 2 panel riêng (Base: CE chuẩn; Improved: Label-Smoothed CE eps=0.1) để đọc rõ đường hội tụ."""
    if base_log is None and imp_log is None:
        return

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=False)

    # Panel trái: Transformer Base (label_smoothing = 0.0)
    ax = axes[0]
    if base_log:
        ep = np.arange(1, len(base_log["train_losses"]) + 1)
        ax.plot(ep, base_log["train_losses"], "-o", color=COLOR_BASE, ms=3, lw=1.8, label="Train Loss")
        ax.plot(ep, base_log["val_losses"], "--s", color="#ff7f0e", ms=3, lw=1.8, label="Validation Loss")
        be = int(base_log.get("best_epoch", -1))
        if be > 0:
            ax.axvline(be, color="#ff7f0e", linestyle=":", alpha=0.8)
            ax.scatter([be], [base_log["best_val_loss"]], color="#ff7f0e", s=50, zorder=5,
                       label=f"Best Val (Ep {be}: {base_log['best_val_loss']:.4f})")
    ax.set_title("(a) Transformer Base (Standard CE, $\\epsilon=0$)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=False)

    # Panel phải: Transformer Improved (label_smoothing = 0.1, theoretical floor ~1.293)
    ax = axes[1]
    if imp_log:
        ep = np.arange(1, len(imp_log["train_losses"]) + 1)
        ax.plot(ep, imp_log["train_losses"], "-o", color=COLOR_IMP, ms=3, lw=1.8, label="Train Loss")
        ax.plot(ep, imp_log["val_losses"], "--s", color="#2ca02c", ms=3, lw=1.8, label="Validation Loss")
        be = int(imp_log.get("best_epoch", -1))
        if be > 0:
            ax.axvline(be, color="#2ca02c", linestyle=":", alpha=0.8)
            ax.scatter([be], [imp_log["best_val_loss"]], color="#2ca02c", s=50, zorder=5,
                       label=f"Best Val (Ep {be}: {imp_log['best_val_loss']:.4f})")
        ax.axhline(1.293, color="gray", linestyle="-.", alpha=0.6, lw=1.1, label="Label-Smooth Floor (~1.293)")
    ax.set_title("(b) Transformer Improved (Label-Smoothed CE, $\\epsilon=0.1$)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=False)

    fig.tight_layout()
    _save_fig(fig, "fig1_loss_curves.png", out_dirs)


def plot_triple_count_comparison(
    base_eval: Optional[Dict[str, Any]],
    imp_eval: Optional[Dict[str, Any]],
    out_dirs: List[Path],
) -> None:
    """Hình 2: So sánh Micro F1 và Exact-set Accuracy theo nhóm số bộ ba (1, 2, >=3)."""
    if base_eval is None or imp_eval is None:
        return

    buckets = ["1", "2", ">=3"]
    labels = ["1 Triple\n(n=369)", "2 Triples\n(n=349)", ">=3 Triples\n(n=1,061)"]
    x = np.arange(len(buckets))
    width = 0.34

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), sharey=True)
    for ax, metric_key, title in [
        (axes[0], "micro_f1", "(a) Full-Triple Micro F1 by Triple Count"),
        (axes[1], "exact_set_acc", "(b) Exact-Set Accuracy by Triple Count"),
    ]:
        b_vals = [base_eval["by_triple_count"][b][metric_key] * 100.0 for b in buckets]
        i_vals = [imp_eval["by_triple_count"][b][metric_key] * 100.0 for b in buckets]
        bars1 = ax.bar(x - width / 2, b_vals, width, color=COLOR_BASE, label="Transformer Base")
        bars2 = ax.bar(x + width / 2, i_vals, width, color=COLOR_IMP, label="Transformer Improved")
        for bars in (bars1, bars2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.2f}%", ha="center", va="bottom", fontsize=8)

        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 42)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(frameon=False)

    axes[0].set_ylabel("Score (%)")
    fig.tight_layout()
    _save_fig(fig, "fig2_triple_count_f1.png", out_dirs)


def plot_seen_unseen_and_domains(
    base_eval: Optional[Dict[str, Any]],
    imp_eval: Optional[Dict[str, Any]],
    out_dirs: List[Path],
) -> None:
    """Hình 3: So sánh Seen vs Unseen Domains và Micro F1 chi tiết trên cả 19 domain."""
    if base_eval is None or imp_eval is None:
        return

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.4), gridspec_kw={"width_ratios": [1.0, 1.55]})

    ax = axes[0]
    groups = ["seen_domains", "unseen_domains"]
    g_labels = ["Seen Domains\n(16 domains, n=966)", "Unseen Domains\n(3 domains, n=813)"]
    x = np.arange(len(groups))
    width = 0.34

    b_vals = [base_eval["seen_vs_unseen_domains"][g]["micro_f1"] * 100.0 for g in groups]
    i_vals = [imp_eval["seen_vs_unseen_domains"][g]["micro_f1"] * 100.0 for g in groups]
    bars1 = ax.bar(x - width / 2, b_vals, width, color=COLOR_BASE, label="Transformer Base")
    bars2 = ax.bar(x + width / 2, i_vals, width, color=COLOR_IMP, label="Transformer Improved")
    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels(g_labels)
    ax.set_ylim(0, 62)
    ax.set_ylabel("Full-Triple Micro F1 (%)")
    ax.set_title("(a) Seen vs. Unseen Domain Generalization")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False)

    ax = axes[1]
    domains = sorted(imp_eval["by_domain"].keys(), key=lambda d: imp_eval["by_domain"][d]["micro_f1"])
    y = np.arange(len(domains))
    h_bar = 0.38

    b_d = [base_eval["by_domain"][d]["micro_f1"] * 100.0 for d in domains]
    i_d = [imp_eval["by_domain"][d]["micro_f1"] * 100.0 for d in domains]
    ax.barh(y - h_bar / 2, b_d, height=h_bar, color=COLOR_BASE, label="Transformer Base")
    ax.barh(y + h_bar / 2, i_d, height=h_bar, color=COLOR_IMP, label="Transformer Improved")
    ax.legend(frameon=False, loc="lower right")

    d_labels = [f"{d}*" if not imp_eval["by_domain"][d].get("seen_in_train", True) else d for d in domains]
    ax.set_yticks(y)
    ax.set_yticklabels(d_labels, fontsize=8)
    ax.set_xlim(0, 102)
    ax.set_xlabel("Full-Triple Micro F1 (%)  (* = Unseen Domain)")
    ax.set_title("(b) Per-Domain Micro F1 Across 19 Test Domains")
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    fig.tight_layout()
    _save_fig(fig, "fig3_seen_unseen_domains.png", out_dirs)


def plot_error_breakdown(
    base_eval: Optional[Dict[str, Any]],
    imp_eval: Optional[Dict[str, Any]],
    out_dirs: List[Path],
) -> None:
    """Hình 4: Phân bố 6 nhóm lỗi định lượng trên tập test (Base vs Improved)."""
    if base_eval is None or imp_eval is None:
        return

    tag_order = [
        ("missing_triples", "Missing Triples"),
        ("hallucination_or_extra", "Hallucination / Extra"),
        ("overlapping_relation_error", "Overlapping Relation Error"),
        ("wrong_entity", "Wrong Entity"),
        ("wrong_predicate", "Wrong Predicate"),
        ("unparseable", "Unparseable Format"),
    ]
    y = np.arange(len(tag_order))
    fig, ax = plt.subplots(figsize=(7.6, 3.9))

    b_cnt = [base_eval["error_summary"]["error_tag_counts"].get(k, 0) for k, _ in tag_order]
    i_cnt = [imp_eval["error_summary"]["error_tag_counts"].get(k, 0) for k, _ in tag_order]
    h = 0.36
    bars1 = ax.barh(y - h / 2, b_cnt, height=h, color=COLOR_BASE, label="Transformer Base")
    bars2 = ax.barh(y + h / 2, i_cnt, height=h, color=COLOR_IMP, label="Transformer Improved")
    for bars in (bars1, bars2):
        for bar in bars:
            w = bar.get_width()
            ax.text(w + 18, bar.get_y() + bar.get_height() / 2, f"{int(w)}", va="center", fontsize=8)

    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in tag_order])
    ax.invert_yaxis()
    ax.set_xlim(0, 1880)
    ax.set_xlabel("Number of Test Examples Exhibiting Error (n = 1,779)")
    ax.set_title("Error Taxonomy Breakdown on WebNLG+ 2020 Test Set")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, loc="lower right")

    fig.tight_layout()
    _save_fig(fig, "fig4_error_breakdown.png", out_dirs)


def main() -> None:
    _setup_style()
    base_log = _load_json_if_exists(Path("outputs/logs/transformer_base/train_log.json"))
    imp_log = _load_json_if_exists(Path("outputs/logs/transformer_improved/train_log.json"))
    base_eval = _load_json_if_exists(Path("results/tables/transformer_base_test_eval.json"))
    imp_eval = _load_json_if_exists(Path("results/tables/transformer_improved_test_eval.json"))

    out_dirs = [Path("results/figures"), Path("report/figures")]
    plot_loss_comparison(base_log, imp_log, out_dirs)
    plot_triple_count_comparison(base_eval, imp_eval, out_dirs)
    plot_seen_unseen_and_domains(base_eval, imp_eval, out_dirs)
    plot_error_breakdown(base_eval, imp_eval, out_dirs)


if __name__ == "__main__":
    main()
