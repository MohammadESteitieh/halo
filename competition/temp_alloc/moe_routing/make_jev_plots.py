"""Generate publication-quality figures for the One MoE Is Already a Crowd + Jev Halo-GRPO writeup."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def _load(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _heldout_weighted_temp5(bank_summary: dict[str, Any]) -> float:
    total_n = 0
    weighted = 0.0
    for sp in ("confirmatory", "ood_transfer", "kubricount_transfer"):
        t5 = bank_summary["splits"][sp]["5x_temp_0.7"]
        n = int(t5["n_scenes"])
        total_n += n
        weighted += n * float(t5["mean_sle"])
    return weighted / max(1, total_n)


def plot_crowd_scaling(bank_summary: dict[str, Any], out_path: Path) -> None:
    splits = [
        ("orchestrator_dev_val", "Dev-Val (N=50)"),
        ("confirmatory", "Confirmatory (N=100)"),
        ("ood_transfer", "OOD Transfer (N=40)"),
        ("kubricount_transfer", "KubriCount 2D (N=50)"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.8), sharey=False)
    for ax, (sp, title) in zip(axes, splits):
        sp_data = bank_summary["splits"].get(sp, {})
        route = sp_data.get("route_sigma_0.30", {})
        prefix = route.get("prefix_k_mean_sle", {})
        ks = sorted(int(k) for k in prefix.keys())
        ys = [prefix[str(k)] for k in ks]
        if ks:
            ax.plot(ks, ys, marker="o", linewidth=2.2, color="#1d4ed8", label="MoE Route (σ=0.30, T=0)")
        if "1x_greedy" in sp_data:
            ax.axhline(sp_data["1x_greedy"]["mean_sle"], linestyle="--", color="#64748b", linewidth=1.4, label="1× Greedy")
        if "5x_temp_0.7" in sp_data:
            ax.axhline(sp_data["5x_temp_0.7"]["mean_sle"], linestyle=":", color="#dc2626", linewidth=1.8, label="5× Temp (T=0.7)")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Crowd Size K")
        ax.set_xticks([1, 2, 4, 5, 8, 12, 16])
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Mean Squared Log10 Error (SLE ↓)")
    axes[0].legend(fontsize=8, loc="upper right")
    fig.suptitle(
        "Persistent MoE Router Perturbation Scaling Across Disjoint Splits (Qwen3-VL-30B-A3B)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_pareto_frontier(
    bank_summary: dict[str, Any],
    eval_k16_base: dict[str, Any],
    eval_k16_grpo: dict[str, Any],
    eval_k5_base: dict[str, Any],
    eval_k5_grpo: dict[str, Any],
    out_path: Path,
) -> None:
    g16 = eval_k16_grpo["heldout_190_overall"]
    b16 = eval_k16_base["heldout_190_overall"]
    b5 = eval_k5_base["heldout_190_overall"]
    g5 = eval_k5_grpo["heldout_190_overall"]
    temp5_sle = _heldout_weighted_temp5(bank_summary)

    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    static_pts = [
        ("1× Greedy", 1.0, float(g16["greedy_mean_sle"]), "#64748b", "s", (8, 4)),
        ("5× Temp (T=0.7)", 5.0, temp5_sle, "#dc2626", "D", (8, 4)),
        ("5× MoE Route (σ=0.30)", 5.0, float(g16["route5_mean_sle"]), "#0ea5e9", "^", (8, 6)),
        ("16× MoE Route (σ=0.30)", 16.0, float(g16["route16_mean_sle"]), "#0369a1", "v", (-125, 8)),
    ]
    for name, x, y, color, marker, offset in static_pts:
        ax.scatter([x], [y], s=110, color=color, marker=marker, zorder=4, label=name)
        ax.annotate(f"{name}\n({y:.4f})", (x, y), textcoords="offset points", xytext=offset, fontsize=8.5, color=color)

    jev_pairs = [
        ("Jev K_cap=5", float(b5["avg_k"]), float(b5["mean_sle"]), float(g5["avg_k"]), float(g5["mean_sle"]), "#d97706"),
        ("Jev K_cap=16 (E/top_k)", float(b16["avg_k"]), float(b16["mean_sle"]), float(g16["avg_k"]), float(g16["mean_sle"]), "#15803d"),
    ]
    for label, bx, by, gx, gy, color in jev_pairs:
        ax.scatter([bx], [by], s=110, facecolors="white", edgecolors=color, linewidths=2.2, zorder=5, label=f"Base {label}")
        ax.scatter([gx], [gy], s=170, color=color, marker="*", zorder=6, label=f"Halo-GRPO {label}")
        ax.annotate("", xy=(gx, gy), xytext=(bx, by), arrowprops=dict(arrowstyle="->", color=color, lw=2.0))
        ax.annotate(
            f"Halo-GRPO {label}\n(K={gx:.2f}, SLE={gy:.4f})",
            (gx, gy),
            textcoords="offset points",
            xytext=(10, -20),
            fontsize=8.8,
            fontweight="bold",
            color=color,
        )

    ax.set_xlabel("Average Frozen 30B VLM Calls per Scene (Compute ↓)", fontsize=10.5)
    ax.set_ylabel("Mean Squared Log10 Error on 190 Held-Out Scenes (SLE ↓)", fontsize=10.5)
    ax.set_title("Accuracy–Compute Pareto Frontier on 190 Untouched Held-Out Scenes (3 Seeds)", fontsize=11.5, fontweight="bold")
    ax.set_xlim(0.2, 17.2)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.0, loc="upper right", framealpha=0.92)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_domain_breakdown(
    bank_summary: dict[str, Any],
    eval_k16_base: dict[str, Any],
    eval_k16_grpo: dict[str, Any],
    eval_k5_grpo: dict[str, Any],
    out_path: Path,
) -> None:
    splits = [
        ("confirmatory", "Confirmatory\n(N=100)"),
        ("ood_transfer", "OOD Transfer\n(N=40)"),
        ("kubricount_transfer", "KubriCount 2D\n(N=50)"),
    ]
    labels = [
        "1× Greedy",
        "5× Temp 0.7",
        "5× Route 0.30",
        "Base Jev (K≤16)",
        "Halo-GRPO Jev (K≤5)",
        "Halo-GRPO Jev (K≤16)",
        "16× Route 0.30",
    ]
    colors = ["#94a3b8", "#ef4444", "#38bdf8", "#a3e635", "#f59e0b", "#15803d", "#0369a1"]
    x = np.arange(len(splits))
    w = 0.11

    fig, ax = plt.subplots(figsize=(11.2, 4.5))
    for i, (lbl, col) in enumerate(zip(labels, colors)):
        vals = []
        for sp, _ in splits:
            sp_bank = bank_summary["splits"][sp]
            if lbl == "1× Greedy":
                vals.append(float(sp_bank["1x_greedy"]["mean_sle"]))
            elif lbl == "5× Temp 0.7":
                vals.append(float(sp_bank["5x_temp_0.7"]["mean_sle"]))
            elif lbl == "5× Route 0.30":
                vals.append(float(sp_bank["route_sigma_0.30"]["prefix_k_mean_sle"]["5"]))
            elif lbl == "16× Route 0.30":
                vals.append(float(sp_bank["route_sigma_0.30"]["prefix_k_mean_sle"]["16"]))
            elif lbl == "Base Jev (K≤16)":
                vals.append(float(eval_k16_base["splits"][sp]["mean_sle"]))
            elif lbl == "Halo-GRPO Jev (K≤5)":
                vals.append(float(eval_k5_grpo["splits"][sp]["mean_sle"]))
            else:
                vals.append(float(eval_k16_grpo["splits"][sp]["mean_sle"]))
        ax.bar(x + (i - 3.0) * w, vals, width=w, label=lbl, color=col)

    ax.set_xticks(x)
    ax.set_xticklabels([t for _, t in splits], fontsize=10)
    ax.set_ylabel("Mean Squared Log10 Error (SLE ↓)", fontsize=10.5)
    ax.set_title("Held-Out Generalization Across In-Distribution, OOD, and 2D KubriCount Transfer", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=4, fontsize=8.2, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bank-summary", required=True)
    p.add_argument("--k16-base", required=True)
    p.add_argument("--k16-grpo", required=True)
    p.add_argument("--k5-base", required=True)
    p.add_argument("--k5-grpo", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bank = _load(Path(args.bank_summary))
    plot_crowd_scaling(bank, out_dir / "fig1_moe_crowd_scaling.png")
    plot_pareto_frontier(
        bank,
        _load(Path(args.k16_base)),
        _load(Path(args.k16_grpo)),
        _load(Path(args.k5_base)),
        _load(Path(args.k5_grpo)),
        out_dir / "fig2_jev_pareto_frontier.png",
    )
    plot_domain_breakdown(
        bank,
        _load(Path(args.k16_base)),
        _load(Path(args.k16_grpo)),
        _load(Path(args.k5_grpo)),
        out_dir / "fig3_heldout_domain_breakdown.png",
    )
    print(f"Wrote 3 figures to {out_dir}")


if __name__ == "__main__":
    main()
