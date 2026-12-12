"""Publication-grade JSON summaries, Markdown tables, and Matplotlib figures."""

import argparse
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

logger = logging.getLogger(__name__)

_PALETTE = {
    "primary": "#1b4f72",
    "accent": "#c0392b",
    "teal": "#117a65",
    "amber": "#b7950b",
    "plum": "#6c3483",
    "slate": "#4d5656",
    "light_gray": "#d5dbdb",
}


def to_json_compatible(obj: Any) -> Any:
    """Recursively convert dataclasses, NumPy arrays, and Paths into JSON-safe types."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return to_json_compatible(asdict(obj))
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.floating):
        val = float(obj)
        return None if np.isnan(val) else val
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(key): to_json_compatible(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json_compatible(item) for item in obj]
    if isinstance(obj, float) and np.isnan(obj):
        return None
    return obj


def _save_figure(fig: Figure, output_path: Path, *, dpi: int = 300) -> Path:
    """Render a headless Figure via FigureCanvasAgg cleanly without pyplot global state."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    FigureCanvasAgg(fig)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    return output_path


def _style_axes(ax: Any) -> None:
    """Apply clean publication styling to a Matplotlib Axes."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.35, color="#7f8c8d")
    ax.tick_params(labelsize=9)


def plot_pilot_allocations(pilot_data: Any, output_path: Path) -> Path:
    """Plot ranked exact losses for all 126 pilot multisets alongside temperature grid baselines."""
    data = to_json_compatible(pilot_data)
    allocs = sorted(data["allocations"], key=lambda item: float(item["mean_sle"]))
    ranks = np.arange(1, len(allocs) + 1)
    losses = np.asarray([float(item["mean_sle"]) for item in allocs], dtype=np.float64)
    is_shared = np.asarray([bool(item["is_shared"]) for item in allocs], dtype=bool)

    fig = Figure(figsize=(11.5, 4.4))
    ax1 = fig.add_subplot(1, 2, 1)
    _style_axes(ax1)
    ax1.plot(ranks, losses, color=_PALETTE["primary"], linewidth=1.8, label="All 126 multisets")
    ax1.scatter(
        ranks[is_shared],
        losses[is_shared],
        color=_PALETTE["accent"],
        s=48,
        zorder=4,
        label="Shared T (5xT)",
    )
    baselines = data.get("baselines") or {}
    if "random_mix" in baselines:
        rm_loss = float(baselines["random_mix"]["mean_sle"])
        ax1.axhline(
            rm_loss, color=_PALETTE["slate"], linestyle=":", linewidth=1.4, label=f"Random mix ({rm_loss:.4f})"
        )
    if "oracle_closest_guess" in baselines:
        ora_loss = float(baselines["oracle_closest_guess"]["mean_sle"])
        ax1.axhline(
            ora_loss, color=_PALETTE["teal"], linestyle="-.", linewidth=1.4, label=f"Oracle 10-call ({ora_loss:.4f})"
        )
    ax1.set_xlabel("Multiset rank (1 = lowest expected SLE)", fontsize=10)
    ax1.set_ylabel("Exact expected squared log10 error", fontsize=10)
    ax1.set_title("dev_pilot exact replay across 126 allocations", fontsize=11, fontweight="bold")
    ax1.legend(frameon=False, fontsize=8, loc="upper left")

    # Right panel: shared temperatures and key baselines bar comparison.
    ax2 = fig.add_subplot(1, 2, 2)
    _style_axes(ax2)
    shared_allocs = sorted([a for a in allocs if a["is_shared"]], key=lambda item: float(item["temperatures"][0]))
    labels = [f"5xT={a['temperatures'][0]:.2g}" for a in shared_allocs]
    vals = [float(a["mean_sle"]) for a in shared_allocs]
    colors = [_PALETTE["primary"]] * len(shared_allocs)

    best_mix = data["best_multiset"]
    labels.append("Best 5D grid")
    vals.append(float(best_mix["mean_sle"]))
    colors.append(_PALETTE["teal"])
    if "1_greedy" in baselines:
        labels.append("1-greedy")
        vals.append(float(baselines["1_greedy"]["mean_sle"]))
        colors.append(_PALETTE["amber"])
    if "random_mix" in baselines:
        labels.append("Random mix")
        vals.append(float(baselines["random_mix"]["mean_sle"]))
        colors.append(_PALETTE["slate"])

    y_pos = np.arange(len(labels))
    ax2.barh(y_pos, vals, color=colors, height=0.65, alpha=0.9)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Exact expected squared log10 error", fontsize=10)
    ax2.set_title("Shared grid vs best multiset and baselines", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return _save_figure(fig, output_path)


def _lookup_t(mapping: Mapping[str, Any], t: float) -> Any:
    if str(t) in mapping:
        return mapping[str(t)]
    for k, v in mapping.items():
        if abs(float(k) - t) < 1e-6:
            return v
    raise KeyError(t)


def plot_part2_error_and_occlusion(part2_data: Any, output_path: Path) -> Path:
    """Plot Part 2 signed log10 error curves, quantiles, and occlusion subgroup trends."""
    data = to_json_compatible(part2_data)
    grid = sorted(float(t) for t in data["grid"])
    effects = data["temp_effects"]

    means = np.asarray([float(_lookup_t(effects, t)["raw_mean_error"]) for t in grid], dtype=np.float64)
    q10 = np.asarray([float(_lookup_t(effects, t)["quantile_10"]) for t in grid], dtype=np.float64)
    q50 = np.asarray([float(_lookup_t(effects, t)["quantile_50"]) for t in grid], dtype=np.float64)
    q90 = np.asarray([float(_lookup_t(effects, t)["quantile_90"]) for t in grid], dtype=np.float64)

    fig = Figure(figsize=(11.5, 4.4))
    ax1 = fig.add_subplot(1, 2, 1)
    _style_axes(ax1)
    ax1.fill_between(grid, q10, q90, color=_PALETTE["primary"], alpha=0.15, label="q10 - q90 band")
    ax1.plot(grid, q50, color=_PALETTE["primary"], marker="o", linewidth=1.8, label="Median (q50)")
    ax1.plot(
        grid, means, color=_PALETTE["accent"], marker="s", linestyle="--", linewidth=1.5, label="Mean signed error"
    )
    ax1.axhline(0.0, color="#2c3e50", linewidth=0.9, linestyle=":")
    ax1.set_xlabel("Temperature T", fontsize=10)
    ax1.set_ylabel("Signed log10(guess / truth)", fontsize=10)
    ax1.set_title("Part 2 signed error & quantile spread", fontsize=11, fontweight="bold")
    ax1.legend(frameon=False, fontsize=8)

    ax2 = fig.add_subplot(1, 2, 2)
    _style_axes(ax2)
    subgroups = data.get("occlusion_subgroups") or {}
    regime_colors = {"low": _PALETTE["teal"], "medium": _PALETTE["amber"], "high": _PALETTE["accent"]}
    for regime in ("low", "medium", "high"):
        if regime not in subgroups:
            continue
        sub = subgroups[regime]
        ys = [float(_lookup_t(sub["mean_error_by_t"], t)) for t in grid]
        ax2.plot(
            grid,
            ys,
            marker="o",
            linewidth=1.8,
            color=regime_colors[regime],
            label=f"{regime} (n={sub['n_scenes']})",
        )
    ax2.axhline(0.0, color="#2c3e50", linewidth=0.9, linestyle=":")
    p_inter = data.get("occlusion_interaction_p")
    subtitle = f" (interaction p={p_inter:.3g})" if p_inter is not None else ""
    ax2.set_xlabel("Temperature T", fontsize=10)
    ax2.set_ylabel("Mean signed log10(guess / truth)", fontsize=10)
    ax2.set_title(f"Error by occlusion regime{subtitle}", fontsize=11, fontweight="bold")
    ax2.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return _save_figure(fig, output_path)


def plot_confirmatory_forest(
    contrasts: Sequence[Mapping[str, Any]],
    output_path: Path,
    *,
    equivalence_margin: float | None = None,
) -> Path:
    """Plot a paired BCa forest plot of confirmatory SLE contrasts with optional equivalence band."""
    if not contrasts:
        raise ValueError("contrasts must be non-empty for plot_confirmatory_forest.")
    n_rows = len(contrasts)
    fig = Figure(figsize=(9.5, max(3.2, 0.65 * n_rows + 1.4)))
    ax = fig.add_subplot(1, 1, 1)
    _style_axes(ax)

    if equivalence_margin is not None:
        ax.axvspan(
            -equivalence_margin,
            equivalence_margin,
            color=_PALETTE["light_gray"],
            alpha=0.45,
            label=f"Equivalence +-M ({equivalence_margin:.4f})",
        )
    ax.axvline(0.0, color="#2c3e50", linewidth=1.1, linestyle="--")

    y_pos = np.arange(n_rows)
    labels: list[str] = []
    for idx, item in enumerate(contrasts):
        mean_diff = float(item["mean_diff"])
        ci_low = float(item["ci_low"])
        ci_high = float(item["ci_high"])
        verdict = str(item.get("verdict") or "")
        color = (
            _PALETTE["teal"]
            if verdict == "superior"
            else _PALETTE["accent"]
            if verdict == "inferior"
            else _PALETTE["primary"]
        )
        ax.errorbar(
            mean_diff,
            idx,
            xerr=[[mean_diff - ci_low], [ci_high - mean_diff]],
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=2.0,
            capsize=4,
            markersize=6.5,
        )
        labels.append(str(item["name"]))

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Paired difference in squared log10 error (< 0 favors first arm)", fontsize=10)
    ax.set_title("Confirmatory paired BCa 95% confidence intervals", fontsize=11, fontweight="bold")
    if equivalence_margin is not None:
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    return _save_figure(fig, output_path)


def plot_transfer_benchmarks(
    transfer_results: Mapping[str, Sequence[Mapping[str, Any]]],
    output_path: Path,
) -> Path:
    """Plot RMSE_log10 / SLE across external and OOD transfer benchmarks."""
    if not transfer_results:
        raise ValueError("transfer_results must be non-empty.")
    benchmarks = list(transfer_results.keys())
    arm_names: list[str] = []
    for rows in transfer_results.values():
        for row in rows:
            name = str(row["arm"])
            if name not in arm_names:
                arm_names.append(name)

    fig = Figure(figsize=(max(8.0, 2.2 * len(benchmarks) + 2.0), 4.5))
    ax = fig.add_subplot(1, 1, 1)
    _style_axes(ax)

    x = np.arange(len(benchmarks), dtype=np.float64)
    width = 0.78 / max(1, len(arm_names))
    palette_cycle = [
        _PALETTE["amber"],
        _PALETTE["slate"],
        _PALETTE["primary"],
        _PALETTE["teal"],
        _PALETTE["accent"],
        _PALETTE["plum"],
    ]

    for a_idx, arm in enumerate(arm_names):
        vals: list[float] = []
        for bench in benchmarks:
            match = next((row for row in transfer_results[bench] if str(row["arm"]) == arm), None)
            vals.append(float(match["mean_sle"]) if match is not None else np.nan)
        offset = (a_idx - (len(arm_names) - 1) / 2.0) * width
        ax.bar(x + offset, vals, width=width * 0.9, label=arm, color=palette_cycle[a_idx % len(palette_cycle)])

    ax.set_xticks(x)
    ax.set_xticklabels(benchmarks, fontsize=9)
    ax.set_ylabel("Mean squared log10 error", fontsize=10)
    ax.set_title("OOD, KubriCount, and Gemma 4 transfer benchmarks", fontsize=11, fontweight="bold")
    ax.legend(frameon=False, fontsize=8, ncol=min(len(arm_names), 4))
    fig.tight_layout()
    return _save_figure(fig, output_path)


def plot_halo_controller_curves(halo_data: Mapping[str, Any], output_path: Path) -> Path:
    """Plot Halo Async-GRPO training trajectory and 3-seed base-vs-trained evaluation."""
    fig = Figure(figsize=(11.5, 4.4))
    ax1 = fig.add_subplot(1, 2, 1)
    _style_axes(ax1)
    train_steps = halo_data.get("train_steps") or []
    train_rewards = halo_data.get("train_rewards") or []
    if train_steps and train_rewards:
        ax1.plot(train_steps, train_rewards, color=_PALETTE["primary"], linewidth=1.8, label="Mean rollout reward")
    ax1.set_xlabel("Async-GRPO training step", fontsize=10)
    ax1.set_ylabel("Mean episode reward", fontsize=10)
    ax1.set_title("Halo adaptive temperature controller training", fontsize=11, fontweight="bold")
    if train_steps and train_rewards:
        ax1.legend(frameon=False, fontsize=8)

    ax2 = fig.add_subplot(1, 2, 2)
    _style_axes(ax2)
    seeds_eval = halo_data.get("seed_evals") or []
    if seeds_eval:
        base_vals = [float(item["base_sle"]) for item in seeds_eval]
        trained_vals = [float(item["trained_sle"]) for item in seeds_eval]
        positions = np.array([0.0, 1.0])
        means = [float(np.mean(base_vals)), float(np.mean(trained_vals))]
        stds = [
            float(np.std(base_vals, ddof=1)) if len(base_vals) > 1 else 0.0,
            float(np.std(trained_vals, ddof=1)) if len(trained_vals) > 1 else 0.0,
        ]
        ax2.bar(
            positions, means, yerr=stds, capsize=5, width=0.45, color=[_PALETTE["slate"], _PALETTE["teal"]], alpha=0.88
        )
        ax2.scatter(np.zeros(len(base_vals)), base_vals, color="#1c2833", zorder=5, s=28)
        ax2.scatter(np.ones(len(trained_vals)), trained_vals, color="#1c2833", zorder=5, s=28)
        ax2.set_xticks(positions)
        ax2.set_xticklabels(["Base Qwen3-4B", "Halo-trained controller"], fontsize=9)
    ax2.set_ylabel("Confirmatory squared log10 error", fontsize=10)
    ax2.set_title("3-seed Halo controller evaluation", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return _save_figure(fig, output_path)


def build_markdown_report(bundle: Mapping[str, Any]) -> str:
    """Format experiment results into clean Markdown summary tables."""
    data = to_json_compatible(bundle)
    lines: list[str] = ["# Temperature Allocation Experiment Report", ""]

    if "pilot" in data:
        pilot = data["pilot"]
        lines.extend(
            [
                "## Part 1: Pilot Exact Replay (`dev_pilot`)",
                "",
                f"- Grid: `{pilot['grid']}`, scenes: `{pilot['num_scenes']}`, draws/T: `{pilot['draws_per_temp']}`, fallback count: `{pilot['fallback_count']:.2f}`",
                f"- Best grid multiset: `{pilot['best_multiset']['temperatures']}` (SLE `{pilot['best_multiset']['mean_sle']:.6f}`, RMSE `{pilot['best_multiset']['rmse_log10']:.4f}`)",
                f"- Best shared T: `{pilot['best_shared']['temperatures'][0]:.2f}` (SLE `{pilot['best_shared']['mean_sle']:.6f}`, RMSE `{pilot['best_shared']['rmse_log10']:.4f}`)",
                f"- 5-fold CV optimism: multiset `+{pilot['optimism_multiset']:.6f}`, shared `+{pilot['optimism_shared']:.6f}`",
                "",
                "| Arm | Calls | Mean SLE | RMSE (log10) | MAE (beans) | Fallback rate |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        rows = [
            ("best_grid_multiset", 5, pilot["best_multiset"]),
            ("best_grid_shared", 5, pilot["best_shared"]),
        ]
        for key in ("1_greedy", "5_greedy", "random_mix", "dev_selected", "oracle_closest_guess"):
            if key in pilot["baselines"]:
                base = pilot["baselines"][key]
                rows.append((key, base["calls_per_scene"], base))
        for name, calls, entry in rows:
            lines.append(
                f"| {name} | {calls} | {entry['mean_sle']:.6f} | {entry['rmse_log10']:.4f} | "
                f"{entry['mean_mae_beans']:.2f} | {entry['fallback_rate']:.3%} |"
            )
        lines.append("")

    if "part2" in data:
        p2 = data["part2"]
        lines.extend(
            [
                "## Part 2: Hurdle Mechanism Analysis",
                "",
                f"- Mechanism verdict: {p2['mechanism_summary']}",
                f"- FE omnibus p={p2['fe_omnibus_p']:.4g}, non-monotonic={p2['is_non_monotonic']}, max opposite-sign scene rate={p2['max_opposite_sign_scene_rate']:.3f}",
                f"- Unseen-scene 5-fold CV RMSE: scene-only `{p2['cv_rmse_scene_only']:.4f}` vs T+scene `{p2['cv_rmse_with_temp']:.4f}`",
                "",
                "| T | Valid rate | FE shift vs T0 | FE p | q10 | q50 | q90 | IQR (90-10) |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        obs_valid = p2["validity_model"]["observed_valid_rate_by_t"]
        for t_val in p2["grid"]:
            eff = _lookup_t(p2["temp_effects"], t_val)
            vr = _lookup_t(obs_valid, t_val)
            lines.append(
                f"| {t_val:.2f} | {float(vr):.3%} | {eff['fe_shift_vs_t0']:+.4f} | {eff['fe_shift_p']:.4g} | "
                f"{eff['quantile_10']:+.4f} | {eff['quantile_50']:+.4f} | {eff['quantile_90']:+.4f} | {eff['iqr_90_10']:.4f} |"
            )
        lines.append("")

    if "part3" in data:
        p3 = data["part3"]
        lines.extend(
            [
                "## Part 3: Surrogate & `dev_val` Frozen Allocations",
                "",
                f"- Frozen `t*_1d`: `{p3['t_star_1d']}` (SLE `{p3['best_1d']['mean_sle']:.6f}`)",
                f"- Frozen `t*_5d`: `{p3['t_star_5d']}` (SLE `{p3['best_5d']['mean_sle']:.6f}`)",
                f"- Dev-fitted bias shift `b_hat`: `{p3['b_hat']:+.5f}` -> bias-corrected 1D SLE `{p3['bias_corrected_1d_mean_sle']:.6f}`",
                "",
            ]
        )

    if data.get("confirmatory_contrasts"):
        lines.extend(
            [
                "## Confirmatory Contrasts",
                "",
                "| Contrast | N | Mean Diff (SLE) | 95% BCa CI | Wilcoxon p | Holm p | Verdict |",
                "| --- | ---: | ---: | --- | ---: | ---: | --- |",
            ]
        )
        for item in data["confirmatory_contrasts"]:
            holm = f"{item['holm_p']:.4g}" if item.get("holm_p") is not None else "-"
            lines.append(
                f"| {item['name']} | {item['n_scenes']} | {item['mean_diff']:+.6f} | "
                f"[{item['ci_low']:+.6f}, {item['ci_high']:+.6f}] | {item['wilcoxon_p']:.4g} | {holm} | {item['verdict']} |"
            )
        lines.append("")

    if data.get("transfer"):
        lines.extend(
            [
                "## Transfer Benchmarks",
                "",
                "| Benchmark | Arm | Mean SLE | RMSE (log10) | MAE (beans) | Valid rate |",
                "| --- | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for bench, rows in data["transfer"].items():
            for row in rows:
                lines.append(
                    f"| {bench} | {row['arm']} | {row['mean_sle']:.6f} | {row['rmse_log10']:.4f} | "
                    f"{row['mean_mae_beans']:.2f} | {row['valid_rate']:.3%} |"
                )
        lines.append("")

    if data.get("halo_controller"):
        hc = data["halo_controller"]
        lines.extend(["## Halo Async-GRPO Controller (`ft-hf`)", ""])
        seed_evals = hc.get("seed_evals") or []
        if seed_evals:
            lines.extend(
                [
                    "| Seed | Base SLE | Trained SLE | Delta |",
                    "| ---: | ---: | ---: | ---: |",
                ]
            )
            for item in seed_evals:
                delta = float(item["trained_sle"]) - float(item["base_sle"])
                lines.append(f"| {item['seed']} | {item['base_sle']:.6f} | {item['trained_sle']:.6f} | {delta:+.6f} |")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def write_report_bundle(bundle: Mapping[str, Any], output_dir: Path) -> dict[str, Path]:
    """Write ``summary.json``, ``report.md``, and all applicable PNG figures into ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    clean_bundle = to_json_compatible(bundle)
    written: dict[str, Path] = {}

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(clean_bundle, indent=2), encoding="utf-8")
    written["summary_json"] = summary_path

    report_path = output_dir / "report.md"
    report_path.write_text(build_markdown_report(clean_bundle), encoding="utf-8")
    written["report_md"] = report_path

    if "pilot" in clean_bundle:
        written["pilot_fig"] = plot_pilot_allocations(clean_bundle["pilot"], output_dir / "pilot_allocations.png")
    if "part2" in clean_bundle:
        written["part2_fig"] = plot_part2_error_and_occlusion(
            clean_bundle["part2"],
            output_dir / "part2_error_and_occlusion.png",
        )
    if clean_bundle.get("confirmatory_contrasts"):
        margin = clean_bundle.get("equivalence_margin")
        written["confirmatory_fig"] = plot_confirmatory_forest(
            clean_bundle["confirmatory_contrasts"],
            output_dir / "confirmatory_forest.png",
            equivalence_margin=float(margin) if margin is not None else None,
        )
    if clean_bundle.get("transfer"):
        written["transfer_fig"] = plot_transfer_benchmarks(
            clean_bundle["transfer"],
            output_dir / "transfer_benchmarks.png",
        )
    if clean_bundle.get("halo_controller"):
        written["halo_fig"] = plot_halo_controller_curves(
            clean_bundle["halo_controller"],
            output_dir / "halo_controller.png",
        )
    return written


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint to generate JSON, Markdown, and PNG report artifacts."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Render JSON, Markdown, and PNG reports from summary bundle.")
    parser.add_argument("--input-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    bundle = json.loads(args.input_json.read_text(encoding="utf-8"))
    written = write_report_bundle(bundle, args.output_dir)
    logger.info("Generated %d report artifacts in %s", len(written), args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
