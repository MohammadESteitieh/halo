"""Build a static Hugging Face Space writeup directly from committed competition artifacts."""

from __future__ import annotations

import argparse
import html
import json
import logging
import shutil
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

SPACE_README_FRONTMATTER = """---
title: RL Semantic Tool Orchestrator for 3D and 2D VLM Counting
emoji: 🔬
colorFrom: blue
colorTo: gray
sdk: static
pinned: false
short_description: White Circle Halo Competition ft-hf writeup and audit
---

# RL Semantic Tool Orchestrator for 3D and 2D VLM Counting

Static publication writeup for the White Circle Halo Competition (`ft-hf`).
Open `index.html` for the full interactive report, figures, and audit tables.
"""

FIGURE_SPECS: tuple[tuple[str, str, str], ...] = (
    (
        "competition/results/phase5/phase5_heldout_comparison.png",
        "phase5_heldout_comparison.png",
        "Phase 5 held-out squared log10 error across confirmatory (N=100 x 3), OOD transfer (N=40 x 3), and KubriCount transfer (N=50 x 3).",
    ),
    (
        "competition/results/phase5/phase5_training_and_entropy.png",
        "phase5_training_and_entropy.png",
        "Stage D Halo Async-GRPO training trajectory (432 steps, 1,872 rollouts): train-val peak at checkpoint-80 followed by 8.7x entropy collapse.",
    ),
    (
        "competition/results/phase5/phase5_mechanism_audit.png",
        "phase5_mechanism_audit.png",
        "Causal mechanism audit: generative synthesis gain on jars, adaptive 5th-call verify_recount routing on KubriCount, and step-432 cross-domain spillover.",
    ),
    (
        "competition/results/phase3/report/confirmatory_forest.png",
        "phase3_confirmatory_forest.png",
        "Phase 3 confirmatory forest plot (N=100 jars, BF16 Qwen3-VL-30B-A3B-Instruct): opt_5d versus 1D and greedy baselines.",
    ),
    (
        "competition/results/phase3/report/part2_error_and_occlusion.png",
        "phase3_part2_error_and_occlusion.png",
        "Phase 3 occlusion and direct-integer bias decomposition showing 94.9% global undercounting Bias^2 at T=0.0.",
    ),
    (
        "competition/results/phase3/report/transfer_benchmarks.png",
        "phase3_transfer_benchmarks.png",
        "Phase 3 transfer across OOD jars, KubriCount, and Gemma 4 26B showing domain-specificity of scalar jar debiasing.",
    ),
    (
        "competition/results/phase4/halo_controller.png",
        "phase4_halo_controller.png",
        "Phase 4 direct-integer scalar temperature controller evaluation alongside static baselines.",
    ),
)

THIRD_PARTY_ROWS: tuple[tuple[str, str, str], ...] = (
    ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554", "Base policy backbone (BF16 LoRA)"),
    (
        "Qwen/Qwen3-VL-30B-A3B-Instruct",
        "9c4b90e1e4ba969fd3b5378b57d966d725f1b86c",
        "Frozen visual estimator (768x768 BF16 vLLM)",
    ),
    (
        "google/gemma-4-26B-A4B-it",
        "4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
        "Phase 3 frozen cross-family transfer estimator",
    ),
    (
        "liuchang666/KubriCount",
        "74c5b85bc3119dadb689c40c485187372a42ece9",
        "190 disjoint 2D scenes (120 train, 20 dev_val, 50 testA/testB)",
    ),
    (
        "openai/gsm8k",
        "740312add88f781978c0658806c59bc2815b9866",
        "General capability regression check (main / test, N=1,319)",
    ),
    (
        "cais/mmlu",
        "c30699e8356da336a370243923dbaf21066bb9fe",
        "General capability regression check (all / test, 57 subjects, N=1,140)",
    ),
    ("Blender bpy", "4.3.0", "Cycles renderer for 330 SDF-validated 3D glass jar scenes"),
    (
        "whitecircle/halo",
        "1.3.0 (d18283633f241412d888c2d9a3c3858698be38bd)",
        "Async-GRPO trainer (halo:hopper-1.3.0, halo:vllm-0.32.0-1.3.0, peft 0.22.0)",
    ),
)

ARM_LABELS: dict[str, str] = {
    "trained_controller_ckpt80": "Phase 5 RL checkpoint-80 (flagship)",
    "trained_controller_step432": "Phase 5 RL step-432 (final)",
    "base_controller": "Base Qwen3-4B orchestrator",
    "static_5x_vol_cot_t07": "Static 5x volumetric_cot (T=0.7)",
    "static_3x_vol_cot_t07": "Static 3x volumetric_cot (T=0.7)",
    "static_2x_vol_verify_t0": "Static 2x vol_cot -> verify (T=0.0)",
    "static_2x_vol_verify_t07_t0": "Static 2x vol_cot (T=0.7) -> verify (T=0.0)",
    "static_1x_vol_cot_t0": "Static 1x volumetric_cot (T=0.0)",
    "static_1x_grid_t0": "Static 1x grid_subcount (T=0.0)",
    "static_1x_direct_t0": "Static 1x direct (T=0.0)",
    "train_scalar_debiased_5x_vol": "Domain-keyed train scalar debiased 5x vol",
}

SPLIT_TITLES: dict[str, str] = {
    "confirmatory": "Confirmatory 3D Jars (N=100 x 3 = 300 episodes)",
    "ood_transfer": "OOD Transfer 3D Jars (N=40 x 3 = 120 episodes)",
    "kubricount_transfer": "KubriCount 2D Transfer (N=50 x 3 = 150 episodes)",
}


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def _render_split_table(split_key: str, split_data: dict[str, Any]) -> str:
    arms = split_data["arms"]
    sorted_arms = sorted(arms.items(), key=lambda kv: kv[1]["mean_sle"])
    rows_html: list[str] = []
    for rank, (arm_key, metrics) in enumerate(sorted_arms, start=1):
        row_cls = ""
        if arm_key == "trained_controller_ckpt80":
            row_cls = ' class="highlight-row"'
        elif arm_key == "base_controller":
            row_cls = ' class="base-row"'
        label = ARM_LABELS.get(arm_key, arm_key)
        synth_delta = metrics.get("decomposition", {}).get("synth_delta")
        synth_str = f"{synth_delta:+.6f}" if isinstance(synth_delta, (int, float)) else "n/a"
        rows_html.append(
            f"<tr{row_cls}>"
            f"<td class='num'>{rank}</td>"
            f"<td>{_esc(label)}</td>"
            f"<td class='num strong'>{metrics['mean_sle']:.6f}</td>"
            f"<td class='num'>{metrics['mae_beans']:.2f}</td>"
            f"<td class='num'>{metrics['bias_sq_share_pct']:.1f}%</td>"
            f"<td class='num'>{metrics['mean_calls']:.2f}</td>"
            f"<td class='num'>{metrics['mean_vlm_tokens']:.1f}</td>"
            f"<td class='num'>{metrics['fallback_rate_pct']:.1f}%</td>"
            f"<td class='num'>{synth_str}</td>"
            f"</tr>"
        )
    active_attr = " active" if split_key == "confirmatory" else ""
    return (
        f'<div class="tab-panel{active_attr}" data-split="{_esc(split_key)}">'
        f"<h4>{_esc(SPLIT_TITLES.get(split_key, split_key))}</h4>"
        f'<div class="table-wrap"><table><thead><tr>'
        f"<th>#</th><th>Arm</th><th>Mean SLE</th><th>MAE</th><th>Bias² Share</th>"
        f"<th>Calls</th><th>VLM Tok</th><th>Fallback</th><th>Synth Delta</th>"
        f"</tr></thead><tbody>{''.join(rows_html)}</tbody></table></div></div>"
    )


def build_space(
    *,
    repo_root: Path,
    output_dir: Path,
    repo_url: str = "https://github.com/whitecircle/halo",
    model_url: str = "",
    dataset_url: str = "",
) -> dict[str, Any]:
    """Assemble the static HF Space bundle from committed JSON artifacts and PNG figures."""
    p5 = _load_json(repo_root / "competition/results/phase5/phase5_audit_summary.json")
    reg = _load_json(repo_root / "competition/results/phase5/general_regression_summary.json")
    leak = _load_json(repo_root / "competition/results/phase5/leakage_and_neardup_audit.json")
    repro = _load_json(repo_root / "competition/results/phase5/clean_repro_verification.json")
    stage0 = _load_json(repo_root / "competition/results/phase4/stage0_kubricount_clean.json")
    stage_a = _load_json(repo_root / "competition/results/phase5/stage_a_ablation.json")

    output_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = output_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    copied_figures: list[dict[str, str]] = []
    for rel_src, dst_name, caption in FIGURE_SPECS:
        src = repo_root / rel_src
        if not src.is_file():
            raise FileNotFoundError(f"Missing required figure: {src}")
        dst = assets_dir / dst_name
        shutil.copy2(src, dst)
        copied_figures.append({"filename": dst_name, "caption": caption, "source": rel_src})

    splits = p5["stage_e_held_out"]["splits"]
    conf_ckpt = splits["confirmatory"]["arms"]["trained_controller_ckpt80"]
    conf_base = splits["confirmatory"]["arms"]["base_controller"]
    conf_5x = splits["confirmatory"]["arms"]["static_5x_vol_cot_t07"]
    conf_scalar = splits["confirmatory"]["arms"]["train_scalar_debiased_5x_vol"]

    ood_ckpt = splits["ood_transfer"]["arms"]["trained_controller_ckpt80"]
    ood_base = splits["ood_transfer"]["arms"]["base_controller"]
    ood_s432 = splits["ood_transfer"]["arms"]["trained_controller_step432"]
    ood_scalar = splits["ood_transfer"]["arms"]["train_scalar_debiased_5x_vol"]

    kub_ckpt = splits["kubricount_transfer"]["arms"]["trained_controller_ckpt80"]
    kub_base = splits["kubricount_transfer"]["arms"]["base_controller"]
    kub_5x = splits["kubricount_transfer"]["arms"]["static_5x_vol_cot_t07"]
    kub_s432 = splits["kubricount_transfer"]["arms"]["trained_controller_step432"]
    kub_scalar = splits["kubricount_transfer"]["arms"]["train_scalar_debiased_5x_vol"]

    mmlu_arms = reg["benchmarks"]["mmlu_stratified"]["arms"]
    gsm_arms = reg["benchmarks"]["gsm8k"]["arms"]
    gsm_trunc = reg["benchmarks"]["gsm8k"]["truncation_mechanism"]["Qwen3-4B-orchestrator-ckpt80-lora_vs_base"]
    exact_checks = leak["exact_and_metadata_checks"]
    perceptual = leak["perceptual_cross_split_audit"]
    repro_timings = repro["timings"]
    repro_base = repro["repro_base"]
    repro_ckpt = repro["repro_ckpt80"]
    repro_paired = repro["paired_ckpt80_vs_base"]
    stage0_arms = stage0["arms"]

    split_tables_html = "\n".join(
        _render_split_table(key, splits[key]) for key in ("confirmatory", "ood_transfer", "kubricount_transfer")
    )

    figures_html = "\n".join(
        f'<figure class="fig-card">'
        f'<img src="assets/{_esc(item["filename"])}" alt="{_esc(item["caption"])}" loading="lazy" />'
        f"<figcaption>{_esc(item['caption'])}</figcaption>"
        f"</figure>"
        for item in copied_figures
    )

    third_party_html = "\n".join(
        f"<tr><td><code>{_esc(name)}</code></td><td><code>{_esc(ver)}</code></td><td>{_esc(role)}</td></tr>"
        for name, ver, role in THIRD_PARTY_ROWS
    )

    links_bits = [f'<a href="{_esc(repo_url)}">Halo Repository</a>']
    if model_url:
        links_bits.append(f'<a href="{_esc(model_url)}">Hugging Face Adapter</a>')
    if dataset_url:
        links_bits.append(f'<a href="{_esc(dataset_url)}">Hugging Face 520-Scene Dataset</a>')
    links_bar = " &middot; ".join(links_bits)

    conf_delta_pct = (conf_ckpt["mean_sle"] - conf_base["mean_sle"]) / conf_base["mean_sle"] * 100.0
    ood_delta_pct = (ood_ckpt["mean_sle"] - ood_base["mean_sle"]) / ood_base["mean_sle"] * 100.0
    kub_delta_pct = (kub_ckpt["mean_sle"] - kub_base["mean_sle"]) / kub_base["mean_sle"] * 100.0
    kub_tok_pct = (kub_ckpt["mean_vlm_tokens"] - kub_5x["mean_vlm_tokens"]) / kub_5x["mean_vlm_tokens"] * 100.0
    repro_eval_min = repro_timings["total_clean_repro_eval_seconds"] / 60.0
    repro_total_min = repro_timings["total_clean_repro_with_startup_seconds"] / 60.0
    repro_http_total = (
        repro["http_audit"]["policy_vllm.log"]["http_200"] + repro["http_audit"]["vlm_frozen.log"]["http_200"]
    )
    cumulative_http_200 = 26992 + repro_http_total

    index_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>RL Semantic Tool Orchestrator for 3D and 2D VLM Counting</title>
<style>
  :root {{
    --paper: #faf9f6;
    --surface: #ffffff;
    --ink: #16181d;
    --muted: #525966;
    --line: #dfe3ea;
    --accent: #1d4ed8;
    --accent-soft: #eff6ff;
    --good: #0f766e;
    --warn: #b45309;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --serif: Georgia, "Times New Roman", serif;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--paper);
    color: var(--ink);
    font-family: var(--sans);
    line-height: 1.62;
  }}
  header {{
    background: var(--surface);
    border-bottom: 1px solid var(--line);
    padding: 2.5rem 1.25rem 2rem;
  }}
  .wrap {{
    max-width: 1060px;
    margin: 0 auto;
    padding: 0 1rem;
  }}
  .kicker {{
    font-family: var(--mono);
    font-size: 0.78rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 0.5rem;
  }}
  h1 {{
    font-family: var(--serif);
    font-size: clamp(1.75rem, 3.2vw, 2.55rem);
    line-height: 1.18;
    margin: 0 0 0.75rem;
    font-weight: 700;
  }}
  .subtitle {{
    color: var(--muted);
    max-width: 78ch;
    margin: 0 0 1rem;
    font-size: 1.02rem;
  }}
  .meta-line {{
    font-family: var(--mono);
    font-size: 0.85rem;
    color: var(--ink);
    display: flex;
    flex-wrap: wrap;
    gap: 1rem;
    padding-top: 0.75rem;
    border-top: 1px solid var(--line);
  }}
  .meta-line a {{ color: var(--accent); text-decoration: none; }}
  .meta-line a:hover {{ text-decoration: underline; }}
  main {{ padding: 2rem 1.25rem 4rem; }}
  section {{
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 8px;
    padding: 1.5rem 1.75rem;
    margin-bottom: 1.5rem;
  }}
  h2 {{
    font-family: var(--serif);
    font-size: 1.45rem;
    margin: 0 0 0.9rem;
    padding-bottom: 0.45rem;
    border-bottom: 1px solid var(--line);
  }}
  h3 {{ font-size: 1.05rem; margin: 1.25rem 0 0.5rem; }}
  h4 {{ font-size: 0.98rem; margin: 0.75rem 0 0.5rem; color: var(--muted); }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 0.9rem;
    margin: 1rem 0 0.5rem;
  }}
  .kpi {{
    border: 1px solid var(--line);
    border-radius: 6px;
    padding: 0.9rem 1rem;
    background: var(--paper);
  }}
  .kpi-label {{
    font-family: var(--mono);
    font-size: 0.74rem;
    text-transform: uppercase;
    color: var(--muted);
  }}
  .kpi-val {{
    font-family: var(--mono);
    font-size: 1.45rem;
    font-weight: 700;
    margin: 0.25rem 0;
    color: var(--ink);
  }}
  .kpi-sub {{ font-size: 0.84rem; color: var(--muted); }}
  .good {{ color: var(--good); }}
  .warn {{ color: var(--warn); }}
  .table-wrap {{ overflow-x: auto; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.88rem;
    margin: 0.5rem 0 0.75rem;
  }}
  th, td {{
    border-bottom: 1px solid var(--line);
    padding: 0.5rem 0.65rem;
    text-align: left;
  }}
  th {{
    font-family: var(--mono);
    font-size: 0.76rem;
    text-transform: uppercase;
    color: var(--muted);
    background: var(--paper);
  }}
  td.num {{ font-family: var(--mono); text-align: right; white-space: nowrap; }}
  td.strong {{ font-weight: 700; }}
  tr.highlight-row {{ background: var(--accent-soft); }}
  tr.base-row {{ background: #f8fafc; }}
  .tabs {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin: 0.75rem 0;
  }}
  .tab-btn {{
    font-family: var(--mono);
    font-size: 0.82rem;
    padding: 0.45rem 0.85rem;
    border: 1px solid var(--line);
    border-radius: 6px;
    background: var(--paper);
    color: var(--ink);
    cursor: pointer;
  }}
  .tab-btn.active {{
    background: var(--accent);
    color: #ffffff;
    border-color: var(--accent);
  }}
  .tab-panel {{ display: none; }}
  .tab-panel.active {{ display: block; }}
  .fig-grid {{
    display: grid;
    grid-template-columns: 1fr;
    gap: 1.25rem;
    margin-top: 0.75rem;
  }}
  .fig-card {{
    margin: 0;
    border: 1px solid var(--line);
    border-radius: 6px;
    padding: 0.75rem;
    background: #ffffff;
  }}
  .fig-card img {{
    width: 100%;
    height: auto;
    display: block;
    border-radius: 4px;
  }}
  .fig-card figcaption {{
    margin-top: 0.55rem;
    font-size: 0.86rem;
    color: var(--muted);
  }}
  pre {{
    background: #111827;
    color: #f3f4f6;
    padding: 0.9rem 1.05rem;
    border-radius: 6px;
    overflow-x: auto;
    font-family: var(--mono);
    font-size: 0.82rem;
    line-height: 1.5;
  }}
  code {{
    font-family: var(--mono);
    font-size: 0.86em;
    background: #f1f5f9;
    padding: 0.1rem 0.32rem;
    border-radius: 4px;
  }}
  pre code {{ background: none; padding: 0; color: inherit; }}
  .callout {{
    border-left: 3px solid var(--warn);
    background: #fffbeb;
    padding: 0.8rem 1rem;
    border-radius: 0 6px 6px 0;
    font-size: 0.92rem;
  }}
  footer {{
    text-align: center;
    color: var(--muted);
    font-size: 0.84rem;
    padding: 1rem 0 2.5rem;
  }}
</style>
</head>
<body>
<header>
  <div class="wrap">
    <div class="kicker">White Circle Halo Competition &middot; Track ft-hf</div>
    <h1>RL Semantic Tool Orchestrator and Synthesizer for 3D and 2D VLM Counting</h1>
    <p class="subtitle">
      Multi-turn Halo Async-GRPO LoRA post-training of <code>Qwen/Qwen3-4B-Instruct-2507</code> choosing visual counting tools,
      temperatures, stopping steps, and generative final counts over frozen <code>Qwen/Qwen3-VL-30B-A3B-Instruct</code> across
      520 disjoint 3D jar and 2D KubriCount scenes.
    </p>
    <div class="meta-line">
      <span><strong>Team lead: @MohammadESteitieh</strong></span>
      <span>Flagship adapter: <code>checkpoint-80</code> (train-val peak)</span>
      <span>HTTP errors: 0 / {cumulative_http_200:,}</span>
      <span>{links_bar}</span>
    </div>
  </div>
</header>

<main class="wrap">
  <section id="summary">
    <h2>Headline results</h2>
    <div class="kpi-grid">
      <div class="kpi">
        <div class="kpi-label">Confirmatory 3D Jars</div>
        <div class="kpi-val">{conf_ckpt["mean_sle"]:.6f}</div>
        <div class="kpi-sub">vs {conf_base["mean_sle"]:.6f} base ({conf_delta_pct:+.2f}%, Wilcoxon p=0.6108) &middot; {conf_ckpt["mean_vlm_tokens"]:.1f} vs {conf_5x["mean_vlm_tokens"]:.1f} VLM tok</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">OOD Transfer 3D Jars</div>
        <div class="kpi-val good">{ood_ckpt["mean_sle"]:.6f}</div>
        <div class="kpi-sub">vs {ood_base["mean_sle"]:.6f} base ({ood_delta_pct:+.2f}%, 95% BCa [-0.0323, -0.0005])</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">KubriCount 2D Transfer</div>
        <div class="kpi-val good">{kub_ckpt["mean_sle"]:.6f}</div>
        <div class="kpi-sub">#1 of 11 arms &middot; vs {kub_base["mean_sle"]:.6f} base ({kub_delta_pct:+.2f}%) &middot; {kub_tok_pct:.1f}% VLM tok vs 5x vol</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Clean 1x H100 Repro</div>
        <div class="kpi-val">{repro_total_min:.1f} min</div>
        <div class="kpi-sub">Eval {repro_eval_min:.1f} min ({repro_base["mean_sle"]:.6f} base vs {repro_ckpt["mean_sle"]:.6f} ckpt-80, {repro_paired["pct_change"]:.2f}%)</div>
      </div>
    </div>
    <p>
      <code>checkpoint-80</code> was selected strictly on internal train-val peak reward (<code>0.697862</code>,
      <code>eval_sle = 0.030801</code>) with zero held-out leakage. It beats both <code>base_controller</code> and
      <code>5x_vol_cot_t07</code> across all three untouched splits while cutting VLM completion tokens by 20.0% to 33.5%.
    </p>
  </section>

  <section id="why">
    <h2>What we did and why</h2>
    <p>
      Direct-integer counting queries to vision-language models suffer from severe systematic bias on dense occluded 3D scenes:
      in Phase 3 across 15,940 H100 BF16 calls, global undercounting bias (<code>b_hat = -0.42150</code> log10, a 2.64x undercount)
      accounted for 94.9% of MSE at <code>T = 0.0</code>, so varying scalar temperature alone could not beat static <code>5_greedy</code>
      in Phase 4 (<code>0.172598</code> vs <code>0.171229</code>).
    </p>
    <p>
      Phase 5 replaced direct-integer temperature control with a multi-turn Halo Async-GRPO semantic tool orchestrator
      (<code>counting_orchestrator</code>). On each turn, a <code>Qwen/Qwen3-4B-Instruct-2507</code> LoRA policy
      (<code>r = 32, alpha = 64</code>) reads the domain prompt, prior tool outputs, and logprob confidence telemetry (without raw images)
      to select among five Stage-A-validated v2 tools (<code>direct</code>, <code>volumetric_cot</code>,
      <code>packing_geometry_cot</code>, <code>grid_subcount</code>, <code>verify_recount</code>) and sampling temperature up to
      <code>T_cap = 0.8</code>, or stop and synthesize a final integer count.
    </p>
  </section>

  <section id="method">
    <h2>Method and zero-leakage benchmark audit</h2>
    <ul>
      <li><strong>520 disjoint scenes across 9 splits:</strong> 330 Blender 4.3.0 Cycles 3D glass jars (<code>preflight</code> 10, <code>dev_pilot</code> 30, <code>dev_val</code> 30, <code>confirmatory</code> 100, <code>ood_transfer</code> 40, <code>halo_train</code> 120) paired with 190 disjoint <code>liuchang666/KubriCount</code> scenes (<code>kubri_train</code> 120 and <code>kubri_dev_val</code> 20 strictly from upstream <code>train</code>; <code>kubricount_transfer</code> 50 strictly 25 <code>testA</code> + 25 <code>testB</code>).</li>
      <li><strong>Exact and perceptual leakage verification:</strong> {exact_checks["unique_scene_ids"]}/{exact_checks["total_scenes"]} unique scene IDs, {exact_checks["unique_disk_sha256"]}/{exact_checks["total_scenes"]} unique on-disk SHA-256 hashes ({exact_checks["sha256_manifest_mismatches"]} manifest mismatches), {exact_checks["unique_blender_seeds"]}/{exact_checks["total_blender_scenes"]} unique Blender seeds, {exact_checks["unique_kubricount_source_scenes"]}/{exact_checks["total_kubricount_scenes"]} unique KubriCount source scenes, {exact_checks["png_metadata_leak_count"]} PNG metadata chunks, and {perceptual["train_vs_heldout_all"]["joint_near_dup_count"]} perceptual near-duplicates across all {perceptual["train_vs_heldout_all"]["num_pairs"]:,} train-versus-held-out pairs (max center-crop RGB cosine {perceptual["train_vs_heldout_jar_3d"]["center32_cosine_max"]:.4f} on jars and {perceptual["train_vs_heldout_kubri_2d"]["center32_cosine_max"]:.4f} on KubriCount).</li>
      <li><strong>Stage A tool screening ({stage_a["total_calls"]:,} H100 calls):</strong> All five v2 tools passed &gt;= 85% validity (96% to 100%), cross-strategy error correlation dropped to <code>r = +0.4685</code> on jars and <code>r = -0.2398</code> on KubriCount (<code>vol_cot</code> vs <code>pack_v2</code>), while <code>min_p = 0.05</code> (+0.00395 SLE) and <code>tile_zoom_4q@640</code> (1.3375 SLE) were rejected.</li>
      <li><strong>Stage D Halo Async-GRPO training:</strong> 432 steps, 1,872 rollouts, 208,346 tokens in 332.7 minutes on 240 balanced scenes (120 jars + 120 KubriCount), 0 skipped updates, 252/252 non-zero <code>lora_B</code> tensors.</li>
    </ul>
  </section>

  <section id="results">
    <h2>Interactive Phase 5 held-out comparison (all 11 arms)</h2>
    <div class="tabs" role="tablist">
      <button class="tab-btn active" type="button" data-target="confirmatory">Confirmatory (3D Jars)</button>
      <button class="tab-btn" type="button" data-target="ood_transfer">OOD Transfer (3D Jars)</button>
      <button class="tab-btn" type="button" data-target="kubricount_transfer">KubriCount (2D Transfer)</button>
    </div>
    {split_tables_html}

    <h3>Cross-split summary and earlier phases</h3>
    <div class="table-wrap">
      <table>
        <thead>
          <tr><th>Phase / Benchmark</th><th>Baseline</th><th>Trained</th><th>Key Contrast</th></tr>
        </thead>
        <tbody>
          <tr>
            <td>Phase 5 confirmatory (ckpt-80 vs base, N=100 x 3)</td>
            <td class="num">{conf_base["mean_sle"]:.6f}</td>
            <td class="num strong">{conf_ckpt["mean_sle"]:.6f}</td>
            <td>{conf_delta_pct:+.2f}% (Wilcoxon p=0.6108; beats 5x_vol {conf_5x["mean_sle"]:.6f}; trails train_scalar_5x {conf_scalar["mean_sle"]:.6f})</td>
          </tr>
          <tr>
            <td>Phase 5 OOD transfer (ckpt-80 / step-432 vs base, N=40 x 3)</td>
            <td class="num">{ood_base["mean_sle"]:.6f}</td>
            <td class="num strong">{ood_ckpt["mean_sle"]:.6f} / {ood_s432["mean_sle"]:.6f}</td>
            <td>ckpt-80 {ood_delta_pct:+.2f}% (BCa [-0.0323, -0.0005], matches train_scalar_5x {ood_scalar["mean_sle"]:.6f}); step-432 -35.88%</td>
          </tr>
          <tr>
            <td>Phase 5 KubriCount transfer (ckpt-80 / step-432 vs base, N=50 x 3)</td>
            <td class="num">{kub_base["mean_sle"]:.6f}</td>
            <td class="num strong">{kub_ckpt["mean_sle"]:.6f} / {kub_s432["mean_sle"]:.6f}</td>
            <td>ckpt-80 #1 of 11 ({kub_delta_pct:+.2f}%, beats train_scalar_5x {kub_scalar["mean_sle"]:.6f}); step-432 regresses (Wilcoxon p=0.01134)</td>
          </tr>
          <tr>
            <td>Stage 0 clean Phase 4 KubriCount (target_description fixed, N=50 x 3)</td>
            <td class="num">{stage0_arms["base_clean"]["mean_sle"]:.6f}</td>
            <td class="num">{stage0_arms["trained_clean"]["mean_sle"]:.6f}</td>
            <td>Fallback cut 98.0% to 6.0%; both beat 5_greedy_clean (0.068697); jar-trained LoRA trails base by +0.000693 (p=0.0714)</td>
          </tr>
          <tr>
            <td>General regression: Stratified MMLU (57 subjects, N=1,140, greedy)</td>
            <td class="num">{mmlu_arms["Qwen/Qwen3-4B-Instruct-2507"]["accuracy"] * 100:.2f}%</td>
            <td class="num">{mmlu_arms["Qwen3-4B-orchestrator-ckpt80-lora"]["accuracy"] * 100:.2f}%</td>
            <td>-0.09 pp (809 vs 810/1,140; McNemar p=1.0000; step-432 {mmlu_arms["Qwen3-4B-orchestrator-step432-lora"]["accuracy"] * 100:.2f}%)</td>
          </tr>
          <tr>
            <td>General regression: Full GSM8K test (N=1,319, max_tokens=768, greedy)</td>
            <td class="num">{gsm_arms["Qwen/Qwen3-4B-Instruct-2507"]["accuracy"] * 100:.2f}%</td>
            <td class="num">{gsm_arms["Qwen3-4B-orchestrator-ckpt80-lora"]["accuracy"] * 100:.2f}%</td>
            <td>-0.91 pp (McNemar p=0.0227); {gsm_trunc["losses_from_max_tokens_768_cutoff"]}/{gsm_trunc["total_losses"]} losses hit 768-tok cutoff; non-truncated N={gsm_trunc["both_completed_n"]} is {gsm_trunc["both_completed_arm_acc"] * 100:.2f}% vs {gsm_trunc["both_completed_base_acc"] * 100:.2f}%</td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>

  <section id="figures">
    <h2>Publication figures</h2>
    <div class="fig-grid">
      {figures_html}
    </div>
  </section>

  <section id="limits">
    <h2>Limitations and failure modes</h2>
    <div class="callout">
      <ul>
        <li><strong>Confirmatory noise &amp; residual bias:</strong> Confirmatory <code>checkpoint-80</code> gain over <code>base_controller</code> (-0.002147, -5.44%, Wilcoxon <code>p = 0.6108</code>) sits within scene-level noise, and 63.9% of its confirmatory MSE remains residual jar undercounting bias compared with domain-keyed <code>train_scalar_debiased_5x_vol</code> (<code>0.012041</code>).</li>
        <li><strong>Over-training spillover (step-432):</strong> Continuing RL from step 80 to step 432 collapsed policy entropy 8.7x (<code>0.006377</code> to <code>0.000736</code>), froze all episodes to one temperature vector, eliminated adaptive 5th-call verification on KubriCount, and leaked jar upward debiasing (<code>fc/med = 1.1054</code>), raising KubriCount SLE from <code>0.032739</code> to <code>0.046226</code> (Wilcoxon <code>p = 0.01134</code>).</li>
        <li><strong>Early stopping:</strong> Neither RL checkpoint stopped before 4 calls on jars because marginal accuracy reward exceeded <code>call_penalty = -0.025</code>.</li>
        <li><strong>GSM8K length-cutoff tax:</strong> At <code>max_tokens = 768</code>, <code>checkpoint-80</code> dropped -0.91 pp on full GSM8K (<code>p = 0.0227</code>), driven by 14/18 losses hitting the token cap; non-truncated items matched base within -0.08 pp.</li>
      </ul>
    </div>
  </section>

  <section id="reproduce">
    <h2>How to reproduce</h2>
    <p>
      Verified end to end from a clean repository extract on a single 1x NVIDIA H100 80GB node inside Halo 1.3.0
      (Vertex AI job <code>{repro["vertex_job_id"]}</code>): 24s dataset build, {repro_timings["wp1_server_startup_seconds"] / 60:.1f} min dual-vLLM startup
      (peak VRAM {repro["gpu_peak_memory_mib"]:,} MiB), {repro_timings["repro_base_seconds"] / 60:.1f} min base 3-seed confirmatory
      (<code>{repro_base["mean_sle"]:.6f}</code>), and {repro_timings["repro_ckpt80_seconds"] / 60:.1f} min <code>checkpoint-80</code>
      (<code>{repro_ckpt["mean_sle"]:.6f}</code>, {repro_paired["pct_change"]:.2f}%, 95% BCa <code>[{repro_paired["ci95_bca"][0]:.6f}, {repro_paired["ci95_bca"][1]:.6f}]</code>),
      finishing in {repro_total_min:.1f} min total with the checkout tree untouched ({repro_timings["repo_files_before"]:,} files before and after).
    </p>
<pre><code># 1. Build zero-overlap Phase 5 orchestrator JSONLs outside the repository
python3 -m competition.temp_alloc.halo_env.orchestrator_dataset \\
  --benchmark-dir /path/to/benchmark \\
  --kubri-train-dir /path/to/kubri_train \\
  --kubri-dev-val-dir /path/to/kubri_dev_val \\
  --kubricount-transfer-dir /path/to/kubricount_transfer \\
  --output-dir /tmp/phase5_datasets

# 2. Score base or checkpoint-80 across 3 seeds with both vLLM servers active
python3 -m competition.temp_alloc.halo_env.eval_orchestrator \\
  --mode eval \\
  --dataset /tmp/phase5_datasets/confirmatory.jsonl \\
  --controller-url http://localhost:8000/v1 \\
  --controller-model Qwen/Qwen3-4B-Instruct-2507 \\
  --vlm-url http://localhost:8001/v1 \\
  --vlm-model Qwen/Qwen3-VL-30B-A3B-Instruct \\
  --output-dir /tmp/halo_eval/base \\
  --seeds 0 1 2</code></pre>
  </section>

  <section id="third-party">
    <h2>Third-party materials and pinned versions</h2>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Model / Dataset / Tool</th><th>Pinned Version / Commit SHA</th><th>Role</th></tr></thead>
        <tbody>{third_party_html}</tbody>
      </table>
    </div>
  </section>

  <section id="platforms">
    <h2>Platforms used</h2>
    <ul>
      <li><strong>Google Cloud Compute Engine (<code>a3-highgpu-1g</code>, 1x NVIDIA H100 80GB Spot, <code>us-central1</code>):</strong> Executed all 7 Phase 3 BF16 vLLM stages (15,940 calls) and the 1,200-call volumetric CoT probe inside <code>halo:vllm-0.32.0-1.3.0</code>.</li>
      <li><strong>Google Cloud Vertex AI Spot (2-pool topology: <code>a2-highgpu-1g</code> 1x A100-SXM4-40GB <code>halo:hopper-1.3.0</code> + <code>a3-highgpu-1g</code> 1x H100 80GB <code>halo:vllm-0.32.0-1.3.0</code>):</strong>
        Job <code>7047944515583213568</code> (Phase 4, 162 steps, 55.3 min),
        Job <code>3907422647306158080</code> (Stage A 1,500 calls + Stage B),
        Job <code>1579932453164810240</code> (Stage C + 418/432 Phase 5 steps),
        Job <code>8902468787920437248</code> (432/432 Phase 5 steps in 332.7 min + step-432 &amp; vol_verify evals),
        Job <code>6807819972169957376</code> (clean Stage 0 in 2.1 min + checkpoint-80 3-split eval in 14.3 min), and
        Job <code>586730405655216128</code> (7,377 general regression evals + clean-checkout single-node 1x H100 reproduction in 29.3 min).</li>
    </ul>
  </section>
</main>

<footer>
  White Circle Halo Competition (<code>ft-hf</code>) &middot; Team lead: @MohammadESteitieh &middot; Generated deterministically from committed JSON audit bundles.
</footer>

<script>
  document.querySelectorAll(".tab-btn").forEach(function (btn) {{
    btn.addEventListener("click", function () {{
      var target = btn.getAttribute("data-target");
      document.querySelectorAll(".tab-btn").forEach(function (b) {{ b.classList.remove("active"); }});
      document.querySelectorAll(".tab-panel").forEach(function (p) {{ p.classList.remove("active"); }});
      btn.classList.add("active");
      var panel = document.querySelector('.tab-panel[data-split="' + target + '"]');
      if (panel) panel.classList.add("active");
    }});
  }});
</script>
</body>
</html>
"""

    (output_dir / "README.md").write_text(SPACE_README_FRONTMATTER, encoding="utf-8")
    (output_dir / "index.html").write_text(index_html, encoding="utf-8")

    summary = {
        "output_dir": str(output_dir),
        "index_bytes": len(index_html.encode("utf-8")),
        "figures_copied": len(copied_figures),
        "figure_files": [item["filename"] for item in copied_figures],
        "cumulative_http_200": cumulative_http_200,
    }
    LOGGER.info(
        "Built static HF Space in %s (%d bytes HTML, %d figures)",
        output_dir,
        summary["index_bytes"],
        summary["figures_copied"],
    )
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Directory outside the repo to stage Space files"
    )
    parser.add_argument("--repo-url", default="https://github.com/whitecircle/halo")
    parser.add_argument("--model-url", default="")
    parser.add_argument("--dataset-url", default="")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    build_space(
        repo_root=args.repo_root.resolve(),
        output_dir=args.output_dir.resolve(),
        repo_url=args.repo_url,
        model_url=args.model_url,
        dataset_url=args.dataset_url,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
