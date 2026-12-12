"""Stage 0 MoE routing perturbation Go/No-Go gate analysis and markdown report generator."""

from __future__ import annotations

import itertools
import math
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from competition.temp_alloc.analysis.metrics import bca_paired_bootstrap, squared_log_error
from competition.temp_alloc.moe_routing.router_hook import mean_pairwise_jaccard


@dataclass(frozen=True, slots=True)
class GateCheck:
    """Pass/fail record for one pre-registered Stage 0 Go/No-Go gate."""

    name: str
    passed: bool
    summary: str
    details: dict[str, Any]


@dataclass(frozen=True, slots=True)
class PilotEvaluationReport:
    """Full Stage 0 evaluation bundle and Go/No-Go verdict."""

    verdict: str
    n_scenes: int
    domains: dict[str, int]
    arm_summaries: dict[str, dict[str, Any]]
    best_routing_arm: str | None
    best_hetero_replay: dict[str, Any] | None
    gates: dict[str, dict[str, Any]]
    paired_contrasts: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def aggregate_log10_median(valid_guesses: Sequence[int], fallback_count: float) -> tuple[float, bool]:
    """Compute geometric/log10-median aggregate, matching Phase 3-5 protocol."""
    if not valid_guesses:
        return float(fallback_count), True
    log_vals = [math.log10(float(g)) for g in valid_guesses]
    return float(10.0 ** statistics.median(log_vals)), False


def _pairwise_signed_error_corr(
    scene_draws: Mapping[str, Sequence[Mapping[str, Any]]],
) -> float:
    """Mean pairwise Pearson r across agent slots (i < j) on shared valid scenes."""
    by_slot: dict[int, dict[str, float]] = defaultdict(dict)
    for scene_id, draws in scene_draws.items():
        for d in draws:
            if d.get("valid") and d.get("parsed_count"):
                truth = float(d["true_count"])
                est = float(d["parsed_count"])
                by_slot[int(d["agent_idx"])][scene_id] = math.log10(est / truth)

    slots = sorted(by_slot.keys())
    if len(slots) < 2:
        return math.nan

    corrs: list[float] = []
    for i_idx in range(len(slots)):
        for j_idx in range(i_idx + 1, len(slots)):
            map_a = by_slot[slots[i_idx]]
            map_b = by_slot[slots[j_idx]]
            common = sorted(set(map_a.keys()) & set(map_b.keys()))
            if len(common) < 3:
                continue
            xa = np.array([map_a[s] for s in common], dtype=np.float64)
            xb = np.array([map_b[s] for s in common], dtype=np.float64)
            if float(np.std(xa)) <= 1e-12 or float(np.std(xb)) <= 1e-12:
                continue
            r = float(np.corrcoef(xa, xb)[0, 1])
            if math.isfinite(r):
                corrs.append(r)
    return float(np.mean(corrs)) if corrs else math.nan


def _summarize_arm_subset(
    records: Sequence[Mapping[str, Any]],
    fallback_by_domain: Mapping[str, float],
) -> dict[str, Any]:
    by_scene: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for rec in records:
        by_scene[str(rec["scene_id"])].append(rec)

    scene_ids = sorted(by_scene.keys())
    scene_sles: dict[str, float] = {}
    scene_maes: list[float] = []
    scene_signed_errs: list[float] = []
    scene_fallbacks: list[float] = []
    scene_jaccards: list[float] = []
    valid_flags: list[bool] = []
    overcount_flags: list[bool] = []
    completion_tokens: list[int] = []

    for sid in scene_ids:
        draws = sorted(by_scene[sid], key=lambda r: int(r["agent_idx"]))
        truth = float(draws[0]["true_count"])
        domain = str(draws[0]["domain"])
        fb = float(draws[0].get("fallback_count") or fallback_by_domain.get(domain, 50.0))

        valid_guesses: list[int] = []
        traces: list[Mapping[str, Sequence[Sequence[int]]]] = []
        for d in draws:
            is_valid = bool(d.get("valid")) and d.get("parsed_count") is not None
            valid_flags.append(is_valid)
            if d.get("completion_tokens") is not None:
                completion_tokens.append(int(d["completion_tokens"]))
            if is_valid:
                g = int(d["parsed_count"])
                valid_guesses.append(g)
                overcount_flags.append(g > truth)
            trace = d.get("expert_trace")
            if isinstance(trace, Mapping) and trace:
                traces.append(trace)

        agg, used_fb = aggregate_log10_median(valid_guesses, fb)
        sle = squared_log_error(agg, truth)
        scene_sles[sid] = sle
        scene_maes.append(abs(agg - truth))
        scene_signed_errs.append(math.log10(agg / truth))
        scene_fallbacks.append(1.0 if used_fb else 0.0)
        if len(traces) >= 2:
            j = mean_pairwise_jaccard(traces)
            if math.isfinite(j):
                scene_jaccards.append(j)

    mean_sle = float(np.mean(list(scene_sles.values()))) if scene_sles else math.nan
    global_bias = float(np.mean(scene_signed_errs)) if scene_signed_errs else math.nan
    bias2_share = float((global_bias**2) / mean_sle) if (math.isfinite(mean_sle) and mean_sle > 1e-12) else math.nan
    pairwise_r = _pairwise_signed_error_corr(by_scene)

    return {
        "n_scenes": len(scene_ids),
        "n_calls": len(records),
        "valid_rate": float(np.mean(valid_flags)) if valid_flags else math.nan,
        "fallback_rate": float(np.mean(scene_fallbacks)) if scene_fallbacks else math.nan,
        "mean_sle": mean_sle,
        "rmse_log10": math.sqrt(mean_sle) if math.isfinite(mean_sle) else math.nan,
        "mae": float(np.mean(scene_maes)) if scene_maes else math.nan,
        "global_bias": global_bias,
        "bias2_share": bias2_share,
        "overcount_rate": float(np.mean(overcount_flags)) if overcount_flags else math.nan,
        "pairwise_error_r": pairwise_r,
        "mean_expert_jaccard": float(np.mean(scene_jaccards)) if scene_jaccards else math.nan,
        "mean_completion_tokens": float(np.mean(completion_tokens)) if completion_tokens else math.nan,
        "scene_sles": scene_sles,
    }


def _replay_best_heterogeneous_mix(
    records_by_arm: Mapping[str, Sequence[Mapping[str, Any]]],
    routing_arms: Sequence[str],
    fallback_by_domain: Mapping[str, float],
    *,
    k_agents: int = 5,
) -> dict[str, Any] | None:
    """Evaluate all multisets of size K drawn from ``1x_greedy`` + ``routing_arms`` via exact slot replay."""
    candidate_arms = [a for a in routing_arms if a in records_by_arm]
    if "1x_greedy" in records_by_arm:
        candidate_arms = ["1x_greedy", *candidate_arms]
    if len(candidate_arms) < 2:
        return None

    # Map arm -> scene_id -> ordered list of records
    arm_scene_draws: dict[str, dict[str, list[Mapping[str, Any]]]] = {}
    common_scenes: set[str] | None = None
    for arm in candidate_arms:
        by_s: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for rec in records_by_arm[arm]:
            by_s[str(rec["scene_id"])].append(rec)
        for s in by_s:
            by_s[s].sort(key=lambda r: int(r["agent_idx"]))
        arm_scene_draws[arm] = by_s
        common_scenes = set(by_s.keys()) if common_scenes is None else (common_scenes & set(by_s.keys()))

    if not common_scenes:
        return None
    scene_ids = sorted(common_scenes)

    best_mix: list[str] | None = None
    best_sle = math.inf
    best_scene_sles: dict[str, float] = {}

    for combo in itertools.combinations_with_replacement(candidate_arms, k_agents):
        if len(set(combo)) < 2:
            continue  # strictly heterogeneous
        # Respect available draws per arm (1x_greedy can appear at most once unless replicated)
        if combo.count("1x_greedy") > 1:
            continue
        scene_sles: dict[str, float] = {}
        for sid in scene_ids:
            used_per_arm: dict[str, int] = defaultdict(int)
            valid_guesses: list[int] = []
            sample_rec = arm_scene_draws[combo[0]][sid][0]
            truth = float(sample_rec["true_count"])
            domain = str(sample_rec["domain"])
            fb = float(sample_rec.get("fallback_count") or fallback_by_domain.get(domain, 50.0))
            for arm in combo:
                idx = used_per_arm[arm]
                used_per_arm[arm] += 1
                draws = arm_scene_draws[arm][sid]
                rec = draws[idx % len(draws)]
                if rec.get("valid") and rec.get("parsed_count") is not None:
                    valid_guesses.append(int(rec["parsed_count"]))
            agg, _ = aggregate_log10_median(valid_guesses, fb)
            scene_sles[sid] = squared_log_error(agg, truth)
        mean_sle = float(np.mean(list(scene_sles.values())))
        if mean_sle < best_sle:
            best_sle = mean_sle
            best_mix = list(combo)
            best_scene_sles = scene_sles

    if best_mix is None:
        return None
    return {
        "arms": best_mix,
        "mean_sle": best_sle,
        "rmse_log10": math.sqrt(best_sle),
        "scene_sles": best_scene_sles,
    }


def evaluate_pilot_records(
    records: Sequence[Mapping[str, Any]],
    *,
    fallback_by_domain: Mapping[str, float] | None = None,
    n_boot: int = 2000,
) -> PilotEvaluationReport:
    """Compute per-arm metrics, paired contrasts, and the 3 pre-registered Go/No-Go gates."""
    fb_map = dict(fallback_by_domain or {"jar_3d": 92.9785, "kubri_2d": 41.0})
    by_arm: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    scene_domains: dict[str, str] = {}
    for rec in records:
        by_arm[str(rec["arm_id"])].append(rec)
        scene_domains[str(rec["scene_id"])] = str(rec["domain"])

    domain_counts: dict[str, int] = defaultdict(int)
    for dom in scene_domains.values():
        domain_counts[dom] += 1

    arm_summaries: dict[str, dict[str, Any]] = {}
    for arm_id, arm_recs in sorted(by_arm.items()):
        overall = _summarize_arm_subset(arm_recs, fb_map)
        by_dom: dict[str, Any] = {}
        for dom in sorted(domain_counts.keys()):
            dom_recs = [r for r in arm_recs if str(r["domain"]) == dom]
            if dom_recs:
                dom_sum = _summarize_arm_subset(dom_recs, fb_map)
                dom_sum.pop("scene_sles", None)
                by_dom[dom] = dom_sum
        overall["by_domain"] = by_dom
        arm_summaries[arm_id] = overall

    routing_arms = [arm for arm in arm_summaries if arm.startswith("route_sigma_") or arm.startswith("drop_p_")]

    # Gate 1: Coherence >= 0.95 and D_expert in [0.15, 0.65]
    gate1_candidates = []
    for arm in routing_arms:
        s = arm_summaries[arm]
        valid = s["valid_rate"]
        jacc = s["mean_expert_jaccard"]
        if math.isfinite(valid) and math.isfinite(jacc) and valid >= 0.95 and 0.15 <= jacc <= 0.65:
            gate1_candidates.append(arm)
    gate1 = GateCheck(
        name="gate1_coherence_and_circuit_diversity",
        passed=bool(gate1_candidates),
        summary=(
            f"PASS ({len(gate1_candidates)} arm(s): {', '.join(gate1_candidates)})"
            if gate1_candidates
            else "FAIL (no routing arm met valid_rate >= 0.95 and D_expert in [0.15, 0.65])"
        ),
        details={"passing_arms": gate1_candidates},
    )

    # Gate 2: Pairwise error correlation r strictly lower than 5x_temp_0.7 by >= 0.08 on >= 1 domain without >0.02 |bias| drift
    temp_arm = arm_summaries.get("5x_temp_0.7")
    gate2_hits: list[dict[str, Any]] = []
    if temp_arm is not None:
        for arm in routing_arms:
            s = arm_summaries[arm]
            for dom, dom_s in s["by_domain"].items():
                temp_dom = temp_arm["by_domain"].get(dom)
                if not temp_dom:
                    continue
                r_route = dom_s["pairwise_error_r"]
                r_temp = temp_dom["pairwise_error_r"]
                b_route = abs(dom_s["global_bias"])
                b_temp = abs(temp_dom["global_bias"])
                if (
                    math.isfinite(r_route)
                    and math.isfinite(r_temp)
                    and (r_temp - r_route) >= 0.08
                    and (b_route - b_temp) <= 0.02
                ):
                    gate2_hits.append(
                        {
                            "arm": arm,
                            "domain": dom,
                            "r_route": r_route,
                            "r_temp": r_temp,
                            "delta_r": r_temp - r_route,
                            "abs_bias_shift": b_route - b_temp,
                        }
                    )
    gate2 = GateCheck(
        name="gate2_error_decorrelation",
        passed=bool(gate2_hits),
        summary=(
            f"PASS ({len(gate2_hits)} arm/domain hit(s), best delta_r={max(h['delta_r'] for h in gate2_hits):.3f})"
            if gate2_hits
            else "FAIL (no routing arm beat 5x_temp_0.7 pairwise error r by >= 0.08 without bias drift)"
        ),
        details={"hits": gate2_hits},
    )

    # Gate 3: Best routing arm (or hetero replay) beats BOTH 1x_greedy and 5x_temp_0.7 by >= 0.002 SLE or >= 8% relative
    best_routing_arm = min(routing_arms, key=lambda a: arm_summaries[a]["mean_sle"]) if routing_arms else None
    best_hetero = _replay_best_heterogeneous_mix(by_arm, routing_arms, fb_map, k_agents=5)

    greedy_sle = arm_summaries["1x_greedy"]["mean_sle"] if "1x_greedy" in arm_summaries else math.nan
    temp_sle = arm_summaries["5x_temp_0.7"]["mean_sle"] if "5x_temp_0.7" in arm_summaries else math.nan
    best_ctrl_sle = (
        min(x for x in (greedy_sle, temp_sle) if math.isfinite(x))
        if (math.isfinite(greedy_sle) or math.isfinite(temp_sle))
        else math.nan
    )

    candidates_sle: list[tuple[str, float]] = []
    if best_routing_arm is not None:
        candidates_sle.append((best_routing_arm, arm_summaries[best_routing_arm]["mean_sle"]))
    if best_hetero is not None:
        candidates_sle.append(("hetero_replay", best_hetero["mean_sle"]))

    gate3_passed = False
    best_cand_name: str | None = None
    best_cand_sle = math.nan
    abs_gain = math.nan
    rel_gain = math.nan
    if candidates_sle and math.isfinite(best_ctrl_sle):
        best_cand_name, best_cand_sle = min(candidates_sle, key=lambda item: item[1])
        abs_gain = best_ctrl_sle - best_cand_sle
        rel_gain = abs_gain / best_ctrl_sle if best_ctrl_sle > 1e-12 else 0.0
        gate3_passed = bool(abs_gain >= 0.002 or rel_gain >= 0.08)

    gate3 = GateCheck(
        name="gate3_accuracy_win",
        passed=gate3_passed,
        summary=(
            f"PASS ({best_cand_name} SLE={best_cand_sle:.5f} vs best control={best_ctrl_sle:.5f}, "
            f"gain={abs_gain:+.5f} / {rel_gain * 100:.1f}%)"
            if gate3_passed
            else f"FAIL (best routing={best_cand_name} SLE={best_cand_sle:.5f} vs best control={best_ctrl_sle:.5f})"
        ),
        details={
            "best_candidate": best_cand_name,
            "best_candidate_sle": best_cand_sle,
            "greedy_sle": greedy_sle,
            "temp_sle": temp_sle,
            "best_control_sle": best_ctrl_sle,
            "abs_gain": abs_gain,
            "rel_gain": rel_gain,
        },
    )

    paired_contrasts: dict[str, dict[str, Any]] = {}
    if best_routing_arm is not None:
        for ctrl in ("1x_greedy", "5x_temp_0.7"):
            if ctrl not in arm_summaries:
                continue
            s_a = arm_summaries[best_routing_arm]["scene_sles"]
            s_b = arm_summaries[ctrl]["scene_sles"]
            common = sorted(set(s_a.keys()) & set(s_b.keys()))
            if len(common) >= 5:
                res = bca_paired_bootstrap(
                    [s_a[s] for s in common],
                    [s_b[s] for s in common],
                    n_boot=n_boot,
                    seed=0,
                )
                paired_contrasts[f"{best_routing_arm}_vs_{ctrl}"] = {
                    "n_scenes": res.n_scenes,
                    "mean_diff": res.mean_diff,
                    "ci_95": [res.ci_low, res.ci_high],
                    "wilcoxon_p": res.wilcoxon_p,
                }

    # Strip per-scene maps from final JSON summary to keep it compact
    compact_arms: dict[str, dict[str, Any]] = {}
    for arm_id, summary in arm_summaries.items():
        clean = dict(summary)
        clean.pop("scene_sles", None)
        compact_arms[arm_id] = clean
    compact_hetero = dict(best_hetero) if best_hetero is not None else None
    if compact_hetero is not None:
        compact_hetero.pop("scene_sles", None)

    all_passed = gate1.passed and gate2.passed and gate3.passed
    return PilotEvaluationReport(
        verdict="GO" if all_passed else "NO-GO",
        n_scenes=len(scene_domains),
        domains=dict(domain_counts),
        arm_summaries=compact_arms,
        best_routing_arm=best_routing_arm,
        best_hetero_replay=compact_hetero,
        gates={
            "gate1": asdict(gate1),
            "gate2": asdict(gate2),
            "gate3": asdict(gate3),
        },
        paired_contrasts=paired_contrasts,
    )


def render_pilot_markdown(report: PilotEvaluationReport) -> str:
    """Render a compact Markdown report for GitHub Issue #12."""
    lines = [
        f"# Stage 0 MoE Routing Perturbation Pilot — Verdict: **{report.verdict}**",
        "",
        f"- Scenes evaluated: `{report.n_scenes}` ({report.domains})",
        f"- Best homogeneous routing arm: `{report.best_routing_arm}`",
        "",
        "## Pre-Registered Go/No-Go Gates",
        "",
        "| Gate | Passed | Summary |",
        "| --- | :---: | --- |",
    ]
    for g in report.gates.values():
        lines.append(f"| `{g['name']}` | {'YES' if g['passed'] else 'NO'} | {g['summary']} |")

    lines.extend(
        [
            "",
            "## Per-Arm Summary (Fixed Prompt, Engine-Parity HF BF16)",
            "",
            "| Arm | Valid | Mean SLE | RMSE | MAE | Bias | Bias²% | Pairwise r | D_expert | Tokens |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for arm_id, s in sorted(report.arm_summaries.items(), key=lambda kv: kv[1]["mean_sle"]):
        jacc = f"{s['mean_expert_jaccard']:.3f}" if math.isfinite(s["mean_expert_jaccard"]) else "—"
        pr = f"{s['pairwise_error_r']:.3f}" if math.isfinite(s["pairwise_error_r"]) else "—"
        b2 = f"{s['bias2_share'] * 100:.1f}%" if math.isfinite(s["bias2_share"]) else "—"
        lines.append(
            f"| `{arm_id}` | {s['valid_rate'] * 100:.1f}% | {s['mean_sle']:.5f} | {s['rmse_log10']:.4f} | "
            f"{s['mae']:.2f} | {s['global_bias']:+.4f} | {b2} | {pr} | {jacc} | {s['mean_completion_tokens']:.1f} |"
        )

    if report.best_hetero_replay:
        hr = report.best_hetero_replay
        lines.extend(
            [
                "",
                f"**Best heterogeneous 5-agent replay:** `{hr['arms']}` -> SLE `{hr['mean_sle']:.5f}` (RMSE `{hr['rmse_log10']:.4f}`)",
            ]
        )

    if report.paired_contrasts:
        lines.extend(["", "## Paired Contrasts (Best Routing Arm vs Controls)", ""])
        for name, c in report.paired_contrasts.items():
            lines.append(
                f"- `{name}` (`N={c['n_scenes']}`): diff `{c['mean_diff']:+.5f}`, "
                f"95% BCa `[{c['ci_95'][0]:+.5f}, {c['ci_95'][1]:+.5f}]`, Wilcoxon `p = {c['wilcoxon_p']:.4g}`"
            )

    return "\n".join(lines) + "\n"
