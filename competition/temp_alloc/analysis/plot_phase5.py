"""Generate reproducible publication-grade Phase 5 PNG figures from committed JSON artifacts."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

logger = logging.getLogger(__name__)


PALETTE = {
    "ckpt80": "#1b6ca8",
    "step432": "#c84b31",
    "base": "#6c757d",
    "vol5x": "#495057",
    "scalar": "#2a9d8f",
    "vol1x": "#8d99ae",
    "verify2x": "#b5838d",
    "accent": "#e76f51",
    "grid": "#e9ecef",
    "text": "#1f2933",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.edgecolor": "#cbd2d9",
            "axes.linewidth": 0.8,
            "xtick.color": "#3e4c59",
            "ytick.color": "#1f2933",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 220,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.16,
        }
    )


def plot_heldout_comparison(audit: dict, out_path: Path) -> None:
    splits = [
        ("confirmatory", "Confirmatory 3D jars (N=100 x 3 seeds)", "ckpt-80 vs base: -5.44% (p=0.611)"),
        ("ood_transfer", "OOD 3D jars (N=40 x 3 seeds)", "ckpt-80 vs base: -24.26% (BCa < 0)"),
        ("kubricount_transfer", "KubriCount 2D transfer (N=50 x 3 seeds)", "ckpt-80 #1 of 11: -12.27% (BCa < 0)"),
    ]
    arm_order = [
        ("trained_controller_ckpt80", "Phase 5 ckpt-80 (RL)", PALETTE["ckpt80"]),
        ("trained_controller_step432", "Phase 5 step-432 (RL)", PALETTE["step432"]),
        ("base_controller", "Phase 5 base Qwen3-4B", PALETTE["base"]),
        ("static_5x_vol_cot_t07", "Static 5x vol_cot @0.7", PALETTE["vol5x"]),
        ("static_1x_vol_cot_t0", "Static 1x vol_cot @0.0", PALETTE["vol1x"]),
        ("static_2x_vol_verify_t0", "Static 2x vol->verify", PALETTE["verify2x"]),
        ("train_scalar_debiased_5x_vol", "Train-scalar 5x vol*", PALETTE["scalar"]),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), sharey=True)
    y = np.arange(len(arm_order))

    for ax, (split_key, title, subtitle) in zip(axes, splits, strict=True):
        arms_data = audit["stage_e_held_out"]["splits"][split_key]["arms"]
        max_x = max(float(arms_data[k]["mean_sle"]) for k, _, _ in arm_order)

        for idx, (arm_key, _label, color) in enumerate(arm_order):
            row = arms_data[arm_key]
            sle = float(row["mean_sle"])
            bias_sq = float(row["bias_sq"])
            var = max(0.0, sle - bias_sq)
            toks = float(row["mean_vlm_tokens"])

            # Solid bar for Bias^2, lighter translucent continuation for Variance
            ax.barh(idx, bias_sq, height=0.62, color=color, edgecolor="none", alpha=0.95)
            ax.barh(
                idx,
                var,
                left=bias_sq,
                height=0.62,
                color=color,
                edgecolor=color,
                linewidth=0.7,
                alpha=0.35,
            )

            weight = "bold" if arm_key == "trained_controller_ckpt80" else "normal"
            ax.text(
                sle + max_x * 0.025,
                idx,
                f"{sle:.4f} ({toks:.0f} tok)",
                va="center",
                ha="left",
                fontsize=8.2,
                fontweight=weight,
                color=PALETTE["text"],
            )

        ax.set_title(f"{title}\n{subtitle}", fontsize=10.2, pad=10, color=PALETTE["text"])
        ax.set_xlabel("Mean squared log10 error (lower is better)")
        ax.set_xlim(0, max_x * 1.48)
        ax.grid(axis="x", color=PALETTE["grid"], linestyle="-", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels([label for _, label, _ in arm_order], fontsize=9.2)
    axes[0].invert_yaxis()

    legend_handles = [
        Patch(facecolor="#495057", alpha=0.95, label="Bias² share of SLE (solid)"),
        Patch(facecolor="#495057", edgecolor="#495057", alpha=0.35, label="Variance share of SLE (shaded)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, -0.065),
        fontsize=9.2,
    )
    fig.suptitle(
        "Phase 5 Held-Out Evaluation Across 3 Untouched Splits (Bias² + Variance Decomposition)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
        color=PALETTE["text"],
    )
    fig.text(
        0.5,
        -0.115,
        "*Train-scalar 5x vol applies domain-keyed log10 shifts fitted on halo_train (+0.155) and kubri_train (+0.014). Phase 5 ckpt-80 cuts VLM tokens 20.0% to 33.5% vs 5x vol.",
        ha="center",
        fontsize=8.3,
        color="#52606d",
    )
    plt.tight_layout(rect=(0.0, 0.02, 1.0, 0.97))
    fig.savefig(out_path)
    plt.close(fig)


def plot_training_and_entropy(curve: dict, out_path: Path) -> None:
    train_steps = curve["train_steps"]
    eval_steps = curve["eval_steps"]

    t_x = np.array([r["step"] for r in train_steps], dtype=float)
    t_rew = np.array([r["reward"] for r in train_steps], dtype=float)
    t_ent = np.array([max(1e-5, r["entropy"]) for r in train_steps], dtype=float)
    t_temp = np.array([r["mean_temp"] for r in train_steps], dtype=float)

    e_x = np.array([r["step"] for r in eval_steps], dtype=float)
    e_rew = np.array([r["eval_reward"] for r in eval_steps], dtype=float)
    e_sle = np.array([r["eval_sle"] for r in eval_steps], dtype=float)
    e_ent = np.array([max(1e-5, r["eval_entropy"]) for r in eval_steps], dtype=float)

    # 15-point centered moving average for train reward and entropy
    win = 15
    kernel = np.ones(win) / win
    t_rew_smooth = np.convolve(t_rew, kernel, mode="valid")
    t_x_smooth = t_x[win // 2 : len(t_x) - (win - 1 - win // 2)]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.0, 6.8), sharex=True)

    # Panel 1: Train reward & Internal Train-Val Reward / SLE
    ax1.plot(t_x, t_rew, color=PALETTE["base"], alpha=0.14, linewidth=0.8, label="Train batch reward")
    ax1.plot(
        t_x_smooth,
        t_rew_smooth,
        color=PALETTE["base"],
        linewidth=1.8,
        label="Train reward (15-step MA)",
    )
    ax1.plot(
        e_x,
        e_rew,
        color=PALETTE["ckpt80"],
        marker="o",
        markersize=6.5,
        linewidth=2.2,
        label="Internal train-val eval_reward",
    )
    ax1.axvline(80, color=PALETTE["ckpt80"], linestyle="--", linewidth=1.2, alpha=0.75)
    ax1.axvline(432, color=PALETTE["step432"], linestyle=":", linewidth=1.3, alpha=0.8)

    ax1.annotate(
        "Selected peak ckpt-80\neval_reward = 0.6979\neval_sle = 0.0308",
        xy=(80, 0.697862),
        xytext=(112, 0.725),
        fontsize=8.6,
        fontweight="bold",
        color=PALETTE["ckpt80"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["ckpt80"], "lw": 1.1},
        bbox={"boxstyle": "round,pad=0.3", "fc": "#edf6fc", "ec": PALETTE["ckpt80"], "lw": 0.8},
    )
    ax1.annotate(
        "Final step-432\neval_reward = 0.5807\neval_sle = 0.0485",
        xy=(432, 0.580743),
        xytext=(315, 0.43),
        fontsize=8.5,
        color=PALETTE["step432"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["step432"], "lw": 1.1},
        bbox={"boxstyle": "round,pad=0.3", "fc": "#fdf1ee", "ec": PALETTE["step432"], "lw": 0.8},
    )

    ax1_r = ax1.twinx()
    ax1_r.plot(
        e_x,
        e_sle,
        color=PALETTE["accent"],
        marker="s",
        markersize=5.2,
        linestyle="--",
        linewidth=1.5,
        label="Internal train-val eval_sle",
    )
    ax1_r.set_ylabel("Internal train-val SLE (lower is better)", color=PALETTE["accent"])
    ax1_r.tick_params(axis="y", colors=PALETTE["accent"])
    ax1_r.set_ylim(0.015, 0.075)
    ax1_r.spines["top"].set_visible(False)

    ax1.set_ylabel("Reward")
    ax1.set_ylim(0.36, 0.84)
    ax1.grid(color=PALETTE["grid"], linestyle="-", linewidth=0.8)
    ax1.spines["top"].set_visible(False)
    ax1.set_title(
        "Stage D Halo Async-GRPO Learning Curve (432 Steps, 1,872 Rollouts, 0 Skipped Updates)",
        pad=8,
    )

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower left", fontsize=8.3, frameon=True, framealpha=0.92)

    # Panel 2: Log-scale entropy collapse + mean temperature
    ax2.semilogy(t_x, t_ent, color=PALETTE["step432"], alpha=0.30, linewidth=1.0, label="Train token entropy")
    ax2.semilogy(
        e_x,
        e_ent,
        color=PALETTE["step432"],
        marker="o",
        markersize=6.2,
        linewidth=2.2,
        label="Internal train-val eval_entropy",
    )
    ax2.axvline(80, color=PALETTE["ckpt80"], linestyle="--", linewidth=1.2, alpha=0.75)
    ax2.axvline(432, color=PALETTE["step432"], linestyle=":", linewidth=1.3, alpha=0.8)
    ax2.axvspan(160, 432, color="#fdf1ee", alpha=0.55, label="Post-collapse regime (entropy < 1e-3)")

    ax2.annotate(
        "8.7x entropy collapse\n0.00638 (step 80) -> 0.00077 (step 160)",
        xy=(160, 0.000767),
        xytext=(195, 0.0045),
        fontsize=8.6,
        fontweight="bold",
        color=PALETTE["step432"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["step432"], "lw": 1.1},
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": PALETTE["step432"], "lw": 0.8},
    )

    ax2_r = ax2.twinx()
    ax2_r.plot(t_x, t_temp, color=PALETTE["scalar"], alpha=0.75, linewidth=1.4, label="Mean rollout temperature")
    ax2_r.set_ylabel("Mean VLM sampling temperature", color=PALETTE["scalar"])
    ax2_r.tick_params(axis="y", colors=PALETTE["scalar"])
    ax2_r.set_ylim(0.05, 0.42)
    ax2_r.spines["top"].set_visible(False)

    ax2.set_ylabel("Policy token entropy (log scale)")
    ax2.set_xlabel("Async-GRPO optimizer step")
    ax2.set_ylim(2e-4, 4e-2)
    ax2.grid(color=PALETTE["grid"], linestyle="-", linewidth=0.8)
    ax2.spines["top"].set_visible(False)
    ax2.set_title("Policy Entropy Collapse After Step 80 Explains Rigid 4-Call Collapse at Step 432", pad=8)

    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=8.2, frameon=True, framealpha=0.92)

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_mechanism_audit(audit: dict, stage_a: dict, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2))

    # Left panel: Cross-strategy error correlation vs temperature-sweep ceiling
    corr = stage_a["cross_strategy_error_corr"]
    pairs = [
        ("vol_cot_t0_vs_pack_v2_t0", "vol_cot vs\npack_geom"),
        ("vol_cot_t0_vs_grid_v2_t0", "vol_cot vs\ngrid_sub"),
        ("vol_cot_t0_vs_direct_t0", "vol_cot vs\ndirect"),
        ("pack_v2_t0_vs_grid_v2_t0", "pack_geom vs\ngrid_sub"),
        ("vol_cot_t0_vs_verify_v2_t0", "vol_cot vs\nverify_recount"),
    ]
    x = np.arange(len(pairs))
    width = 0.36
    jar_vals = [float(corr["jar_3d"][k]["pearson_r"]) for k, _ in pairs]
    kub_vals = [float(corr["kubri_2d"][k]["pearson_r"]) for k, _ in pairs]

    ax1.axhspan(0.69, 0.82, color="#ffe8cc", alpha=0.75, label="Same-prompt T-sweep ceiling (r = 0.69 to 0.82)")
    ax1.axhline(0.0, color="#9fb3c8", linewidth=0.9)
    b1 = ax1.bar(x - width / 2, jar_vals, width, color=PALETTE["ckpt80"], label="3D jars (dev_val, N=30)")
    b2 = ax1.bar(x + width / 2, kub_vals, width, color=PALETTE["scalar"], label="2D KubriCount (dev_val, N=20)")

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        offset = 0.03 if h >= 0 else -0.065
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            h + offset,
            f"{h:+.2f}",
            ha="center",
            va="bottom" if h >= 0 else "top",
            fontsize=8.0,
            color=PALETTE["text"],
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in pairs], fontsize=8.6)
    ax1.set_ylim(-0.36, 1.24)
    ax1.set_ylabel("Signed log10 error correlation (Pearson r)")
    ax1.set_title("A. Strategy Switching Decorrelates VLM Errors\n(Breaks the r = 0.69-0.82 Temperature Ceiling)")
    ax1.grid(axis="y", color=PALETTE["grid"], linewidth=0.8)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True, framealpha=0.95)

    # Right panel: KubriCount routing + synthesis spillover across Base, ckpt-80, step-432
    kub_arms = audit["stage_e_held_out"]["splits"]["kubricount_transfer"]["arms"]
    kub_adapt = audit["kubricount_adaptive_5th_call_analysis"]

    arms_lbl = ["Base\nQwen3-4B", "Phase 5\nckpt-80", "Phase 5\nstep-432"]
    x2 = np.arange(3)
    premature_2 = [
        kub_adapt["base_controller"]["calls_2_premature_false_agreement"]["n"],
        kub_adapt["trained_controller_ckpt80"]["calls_2_premature_false_agreement"]["n"],
        0,
    ]
    verify_5th = [
        kub_adapt["base_controller"]["calls_5"]["verify_recount_count"],
        kub_adapt["trained_controller_ckpt80"]["calls_5"]["verify_recount_count"],
        0,
    ]
    fc_med = [
        float(kub_arms["base_controller"]["decomposition"]["mean_fc_over_med"]),
        float(kub_arms["trained_controller_ckpt80"]["decomposition"]["mean_fc_over_med"]),
        float(kub_arms["trained_controller_step432"]["decomposition"]["mean_fc_over_med"]),
    ]
    sles = [
        float(kub_arms["base_controller"]["mean_sle"]),
        float(kub_arms["trained_controller_ckpt80"]["mean_sle"]),
        float(kub_arms["trained_controller_step432"]["mean_sle"]),
    ]

    w2 = 0.34
    r1 = ax2.bar(
        x2 - w2 / 2,
        premature_2,
        w2,
        color=PALETTE["step432"],
        label="Premature 2-call exits (SLE 0.376 on base)",
    )
    r2 = ax2.bar(
        x2 + w2 / 2,
        verify_5th,
        w2,
        color=PALETTE["ckpt80"],
        label="Adaptive 5th-call verify_recount (MWU p=0.00068)",
    )
    for bar in list(r1) + list(r2):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h + 1.2,
            f"{int(h)}",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color=PALETTE["text"],
        )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(
        [f"{lbl}\n(SLE {sle:.4f})" for lbl, sle in zip(arms_lbl, sles, strict=True)],
        fontsize=8.8,
    )
    ax2.set_ylim(0, 74)
    ax2.set_ylabel("Episodes out of 150 (KubriCount 50 x 3 seeds)")
    ax2.grid(axis="y", color=PALETTE["grid"], linewidth=0.8)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)

    ax2_r = ax2.twinx()
    ax2_r.plot(
        x2,
        fc_med,
        color="#d97706",
        marker="D",
        markersize=7.0,
        linewidth=2.0,
        label="Synthesis ratio final_count / median",
    )
    ax2_r.axhline(1.0, color="#d97706", linestyle=":", linewidth=1.0, alpha=0.6)
    for xi, ratio in zip(x2, fc_med, strict=True):
        x_off = -0.18 if xi == 1 else 0.0
        ax2_r.text(
            xi + x_off,
            ratio + 0.011,
            f"{ratio:.3f}x",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#b45309",
            bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "#f59e0b", "lw": 0.6, "alpha": 0.92},
        )
    ax2_r.set_ylabel("Synthesis ratio final_count / median", color="#b45309")
    ax2_r.tick_params(axis="y", colors="#b45309")
    ax2_r.set_ylim(0.97, 1.16)
    ax2_r.spines["top"].set_visible(False)

    ax2.set_title(
        "B. KubriCount Mechanism: Adaptive Verify vs Spillover\n(ckpt-80 Wins #1; step-432 Over-Amplifies +10.5%)"
    )

    h1, lb1 = ax2.get_legend_handles_labels()
    h2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, lb1 + lb2, loc="upper left", fontsize=7.8, frameon=True, framealpha=0.94)

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase5-dir",
        type=Path,
        default=Path("competition/results/phase5"),
    )
    args = parser.parse_args()

    _configure_style()
    audit = json.loads((args.phase5_dir / "phase5_audit_summary.json").read_text(encoding="utf-8"))
    stage_a = json.loads((args.phase5_dir / "stage_a_ablation.json").read_text(encoding="utf-8"))
    curve = json.loads((args.phase5_dir / "stage_d_training_curve.json").read_text(encoding="utf-8"))

    p1 = args.phase5_dir / "phase5_heldout_comparison.png"
    p2 = args.phase5_dir / "phase5_training_and_entropy.png"
    p3 = args.phase5_dir / "phase5_mechanism_audit.png"

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    plot_heldout_comparison(audit, p1)
    plot_training_and_entropy(curve, p2)
    plot_mechanism_audit(audit, stage_a, p3)
    for path in (p1, p2, p3):
        logger.info("Wrote %s (%s bytes)", path, f"{path.stat().st_size:,}")


if __name__ == "__main__":
    main()
