"""Generate compact, legible publication figures for One MoE Contains the Wisdom of the Crowd."""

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
        ("orchestrator_dev_val", "Validation (N=50)"),
        ("confirmatory", "In-Domain 3D Jars (N=100)"),
        ("ood_transfer", "Unseen 3D Jars (N=40)"),
        ("kubricount_transfer", "2D Objects (N=50)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6), sharey=False)
    for ax, (sp, title) in zip(axes.flat, splits):
        sp_data = bank_summary["splits"].get(sp, {})
        route = sp_data.get("route_sigma_0.30", {})
        prefix = route.get("prefix_k_mean_sle", {})
        ks = sorted(int(k) for k in prefix.keys())
        ys = [prefix[str(k)] for k in ks]
        if ks:
            ax.plot(ks, ys, marker="o", markersize=4, linewidth=1.9, color="#1d4ed8", label="MoE Routed (sigma=0.30, T=0)")
        if "1x_greedy" in sp_data:
            ax.axhline(sp_data["1x_greedy"]["mean_sle"], linestyle="--", color="#64748b", linewidth=1.3, label="1x Greedy")
        if "5x_temp_0.7" in sp_data:
            ax.axhline(sp_data["5x_temp_0.7"]["mean_sle"], linestyle=":", color="#dc2626", linewidth=1.6, label="5x Temp (T=0.7)")
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.set_xticks([1, 2, 4, 5, 8, 12, 16])
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.25)
    axes[1, 0].set_xlabel("Crowd Size K", fontsize=9)
    axes[1, 1].set_xlabel("Crowd Size K", fontsize=9)
    axes[0, 0].set_ylabel("Mean SLE (lower is better)", fontsize=9)
    axes[1, 0].set_ylabel("Mean SLE (lower is better)", fontsize=9)
    axes[0, 0].legend(fontsize=7.2, loc="upper right", framealpha=0.92)
    fig.suptitle("Internal MoE Router Perturbation Scaling (Qwen3-VL-30B-A3B)", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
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

    fig, ax = plt.subplots(figsize=(6.8, 4.1))
    static_pts = [
        ("1x Greedy", 1.0, float(g16["greedy_mean_sle"]), "#64748b", "s", (8, -4)),
        ("5x Temp (T=0.7)", 5.0, temp5_sle, "#dc2626", "D", (8, -4)),
        ("5x MoE Routed", 5.0, float(g16["route5_mean_sle"]), "#0ea5e9", "^", (-35, -24)),
        ("16x MoE Routed", 16.0, float(g16["route16_mean_sle"]), "#0369a1", "v", (-95, 8)),
    ]
    for name, x, y, color, marker, offset in static_pts:
        ax.scatter([x], [y], s=75, color=color, marker=marker, zorder=4, label=name)
        ax.annotate(f"{name}\n({y:.4f})", (x, y), textcoords="offset points", xytext=offset, fontsize=7.8, color=color)

    pairs = [
        ("Decision (K<=5)", float(b5["avg_k"]), float(b5["mean_sle"]), float(g5["avg_k"]), float(g5["mean_sle"]), "#d97706", (8, 6)),
        ("Decision (K<=16)", float(b16["avg_k"]), float(b16["mean_sle"]), float(g16["avg_k"]), float(g16["mean_sle"]), "#15803d", (10, -14)),
    ]
    for label, bx, by, gx, gy, color, ann_off in pairs:
        ax.scatter([bx], [by], s=75, facecolors="white", edgecolors=color, linewidths=1.8, zorder=5, label=f"Base {label}")
        ax.scatter([gx], [gy], s=130, color=color, marker="*", zorder=6, label=f"GRPO {label}")
        ax.annotate("", xy=(gx, gy), xytext=(bx, by), arrowprops=dict(arrowstyle="->", color=color, lw=1.7))
        ax.annotate(
            f"GRPO {label}\n(K={gx:.2f}, SLE={gy:.4f})",
            (gx, gy),
            textcoords="offset points",
            xytext=ann_off,
            fontsize=7.8,
            fontweight="bold",
            color=color,
        )

    ax.set_xlabel("Average 30B MoE Passes per Task (lower is cheaper)", fontsize=9)
    ax.set_ylabel("Mean SLE on 190 Held-Out Tasks (lower is better)", fontsize=9)
    ax.set_title("Accuracy vs. Compute Trade-Off on 190 Held-Out Tasks (3 Seeds)", fontsize=10, fontweight="bold")
    ax.set_xlim(0.2, 17.2)
    ax.set_ylim(0.0252, 0.0408)
    ax.tick_params(labelsize=8)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.2, loc="upper right", framealpha=0.94)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_domain_breakdown(
    bank_summary: dict[str, Any],
    eval_k16_base: dict[str, Any],
    eval_k16_grpo: dict[str, Any],
    eval_k5_grpo: dict[str, Any],
    out_path: Path,
) -> None:
    splits = [
        ("confirmatory", "In-Domain 3D Jars\n(N=100)"),
        ("ood_transfer", "Unseen 3D Jars (OOD)\n(N=40)"),
        ("kubricount_transfer", "2D Objects\n(N=50)"),
    ]
    labels = [
        "1x Greedy",
        "5x Temp (T=0.7)",
        "5x MoE Routed",
        "Base Decision (K<=16)",
        "GRPO Decision (K<=5)",
        "GRPO Decision (K<=16)",
        "16x MoE Routed",
    ]
    colors = ["#94a3b8", "#ef4444", "#38bdf8", "#a3e635", "#f59e0b", "#15803d", "#0369a1"]
    x = np.arange(len(splits))
    w = 0.11

    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    for i, (lbl, col) in enumerate(zip(labels, colors)):
        vals = []
        for sp, _ in splits:
            sp_bank = bank_summary["splits"][sp]
            if lbl == "1x Greedy":
                vals.append(float(sp_bank["1x_greedy"]["mean_sle"]))
            elif lbl == "5x Temp (T=0.7)":
                vals.append(float(sp_bank["5x_temp_0.7"]["mean_sle"]))
            elif lbl == "5x MoE Routed":
                vals.append(float(sp_bank["route_sigma_0.30"]["prefix_k_mean_sle"]["5"]))
            elif lbl == "16x MoE Routed":
                vals.append(float(sp_bank["route_sigma_0.30"]["prefix_k_mean_sle"]["16"]))
            elif lbl == "Base Decision (K<=16)":
                vals.append(float(eval_k16_base["splits"][sp]["mean_sle"]))
            elif lbl == "GRPO Decision (K<=5)":
                vals.append(float(eval_k5_grpo["splits"][sp]["mean_sle"]))
            else:
                vals.append(float(eval_k16_grpo["splits"][sp]["mean_sle"]))
        ax.bar(x + (i - 3.0) * w, vals, width=w, label=lbl, color=col)

    ax.set_xticks(x)
    ax.set_xticklabels([t for _, t in splits], fontsize=8.8)
    ax.set_ylabel("Mean SLE (lower is better)", fontsize=9)
    ax.set_title("Held-Out Error by Domain", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 0.053)
    ax.tick_params(labelsize=8)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=3, fontsize=7.0, loc="upper right", framealpha=0.94)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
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
    print(f"Wrote 3 compact figures to {out_dir}")


if __name__ == "__main__":
    main()
