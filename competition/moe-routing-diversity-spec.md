# Experimental Spec: Internal Wisdom of Crowds via MoE Expert Routing Perturbation

**Status:** Draft for Go/No-Go Pilot (does **not** block or overwrite PR #11 / Phase 5 backup)
**Target Branch:** `exp/moe-routing-crowd` (branched cleanly off `bader/temp-alloc-impl` once reviewed)
**Owner:** @MohammadESteitieh
**Primary Execution / Compute Coordination:** @B2707, @zaifnatra, @raeganvr

---

## 1. Motivation & Core Hypothesis

Our Phase 3–4 temperature studies (15,940+ H100 calls + Halo Async-GRPO) established a clean negative result: **output sampling temperature $T_{\text{out}}$ is the wrong diversity axis for Wisdom of Crowds in a single model.**

- Output temperature injects noise only *after* all transformer layers have computed the same internal representation.
- On short direct-integer answers, $T_{\text{out}} \in [0.0, 1.3]$ left median error frozen at `-0.4115` log10 (`FE omnibus p = 0.6171`, `0%` overcounts) and pairwise error correlation high (`r = 0.69–0.82`).
- On longer volumetric CoT traces, $T_{\text{out}} = 1.3$ collapsed format validity to `35.0%` (`60.8%` length-truncated multilingual gibberish), and heterogeneous 5D temperature mixing still lost to homogeneous `5 x T = 0.7` (`p = 0.2988`).
- Phase 5 (`counting_orchestrator`) broke error correlation by switching between 5 different prompts, **but changing prompts introduces a prompt confound** and makes the system complex without clear statistical separation over single-call `volumetric_cot` on OOD jars (`0.0273` vs `0.0260`).

### Proposed Replacement Parameter: Persistent MoE Expert Routing Perturbation ($\sigma_{\text{route}}$)

Sparse Mixture-of-Experts (MoE) models such as `Qwen/Qwen3-VL-30B-A3B-Instruct` (128 experts per layer, top-8 active) and `Qwen/Qwen3-30B-A3B-Instruct-2507` activate only ~6% of their expert parameters on any forward pass. **One frozen MoE checkpoint already contains thousands of distinct sub-networks ("internal agents").**

**Core Hypothesis ("One MoE Is Already a Crowd"):**
Holding **one prompt fixed**, **weights frozen**, and **output decoding strictly greedy (`T_out = 0.0`)**, perturbing each agent's MoE router logits with a **persistent, agent-specific bias vector** instantiates $K$ coherent internal sub-models that:
1. Retain high generation coherence ($\ge 95\%$ valid) without token-level gibberish,
2. Decorrelate prediction errors strictly better than output-temperature sampling (`T_out = 0.7`), and
3. Produce a genuine Wisdom-of-Crowds accuracy improvement over both `1x greedy` and `5x output-temperature` ensembles at matched inference cost.

---

## 2. Strict Experimental Hygiene (Anti-Confound Rules)

1. **One fixed prompt per domain — never varied across agents or arms.** No prompt engineering mid-study, no multi-tool prompt switching.
2. **Zero output-sampling noise on routing arms:** Lock `T_out = 0.0` (greedy decoding, `top_p = 1.0`, `min_p = 0.0`) on all routing-perturbation arms so 100% of cross-agent diversity originates inside the MoE routers.
3. **Engine parity:** During the pilot, run **every** arm—including the `T_out = 0.7` output-temperature control—through the exact same BF16 inference runner (`transformers` PyTorch on 1x H100 80GB) to eliminate vLLM vs. HF batching/kernel confounds.
4. **Matched compute budget:** All swarm arms use $K = 5$ calls per scene, `max_tokens = 384`, identical `768x768` image resolution, and the same `FINAL_COUNT: <int>` parser.
5. **Preserve PR #11 as our safe submission backup:** Do not modify `bader/temp-alloc-impl`, PR #11, or the published `Riseify` Hugging Face repos until the Go/No-Go pilot decides whether to scale.

---

## 3. Exact Mathematical Definition of the Routing Parameter

Let a sparse MoE model have $L$ MoE layers, each with $E$ experts ($E = 128$, top-$k = 8$ for `Qwen3-VL-30B-A3B-Instruct`) and router logit vector $g_\ell(x) \in \mathbb{R}^E$ for token hidden state $x$.

### Primary Parameter: Persistent Agent-Level Router Bias ($\sigma_{\text{route}} \ge 0$)

For swarm agent $k \in \{1, \dots, K\}$ and MoE layer $\ell \in \{1, \dots, L\}$, sample **once per agent** (deterministically from `SHA256(split, scene_id, arm_id, agent_idx, layer_idx)`):
$$b_{\ell, k} \sim \mathcal{N}(0, I_E)$$
Hold $b_{\ell, k}$ **fixed across every prompt and generated token** of agent $k$'s forward pass (making agent $k$ a coherent persistent sub-network rather than per-token flicker).

At each token $x$ in layer $\ell$, compute the perturbed selection logits:
$$\tilde{g}_\ell(x) = g_\ell(x) + \sigma_{\text{route}} \cdot s_\ell(x) \cdot b_{\ell, k}, \qquad s_\ell(x) = \mathrm{std}\big(g_\ell(x)\big) + 10^{-6}$$
where scaling by the per-token logit standard deviation $s_\ell(x)$ makes $\sigma_{\text{route}}$ dimensionless and invariant across layers.

**Selection-Only vs. Full-Logit Routing (Halo-aligned detail):**
- **Default (`selection_only = True`):** Use $\tilde{g}_\ell(x)$ to select the top-$k$ expert indices $S_\ell(x) = \mathrm{TopK}(\tilde{g}_\ell(x), k)$, then compute the normalized gating weights from the **unperturbed** logits $g_\ell(x)$ over $S_\ell(x)$ (matching Halo's own DeepSeek-V3 bias-update routing convention). This preserves expert output scale and prevents logit distortion.
- **Ablation (`selection_only = False`):** Pass $\tilde{g}_\ell(x)$ into both top-$k$ selection and softmax weighting (verified on a 10-scene micro-check in Stage 0).

### Secondary Control Parameter: Persistent Expert Dropout ($p_{\text{drop}} \in [0, 1)$)

For each agent $k$ and layer $\ell$, deterministically mask a random subset $M_{\ell, k} \subset \{1, \dots, E\}$ of size $\lfloor p_{\text{drop}} E \rfloor$ by setting $\tilde{g}_{\ell, e}(x) = -\infty$ for $e \in M_{\ell, k}$ across the entire generation, forcing agents onto disjoint expert circuits.

### Mechanistic Instrumentation (Logged Inside the Hook)

For every scene and pair of agents $(i, j)$ in a swarm, record the **mean top-$k$ expert Jaccard distance** across layers (computed on the prefill final token and first 32 decode tokens):
$$D_{\text{expert}}(i, j) = \frac{1}{L} \sum_{\ell=1}^{L} \left(1 - \frac{|S_{\ell, i} \cap S_{\ell, j}|}{|S_{\ell, i} \cup S_{\ell, j}|}\right)$$
This directly tests whether prediction diversity tracks internal circuit diversity.

---

## 4. Fixed Prompts & Datasets

Reuse our audited, zero-overlap 520-scene dataset (`330` Blender 3D jars + `190` KubriCount 2D scenes) with **one locked prompt per domain** (taken verbatim from Phase 5 `volumetric_cot` so all baselines are directly comparable):

- **3D Jars (`jar_3d`):**
  > Estimate the total number of {target_description}.
  > Work through three brief steps:
  > 1. Estimate how many beans are visible on the front surface.
  > 2. Estimate the jar's depth in bean layers and hidden interior beans behind the surface.
  > 3. Sum visible and hidden interior beans into the total count.
  > Keep your explanation under 120 words and end with one final line:
  > FINAL_COUNT: `<positive integer>`

- **2D Objects (`kubri_2d`):**
  > Estimate the total number of {target_description}.
  > Work through three brief steps:
  > 1. Scan foreground, midground, and background clusters to note object density.
  > 2. Count clearly separated items plus partially occluded visible instances without double-counting.
  > 3. Sum the cluster counts into the total visible count.
  > Keep your explanation under 120 words and end with one final line:
  > FINAL_COUNT: `<positive integer>`

*(Optional secondary benchmark if pilot passes: 100–200 two-sided text numerical guesstimation / Fermi estimation items on `Qwen/Qwen3-30B-A3B-Instruct-2507` — full Halo EP + LoRA + vLLM weight-sync support — to verify generality beyond visual counting.)*

---

## 5. Stage 0: 30–45 Minute H100 Go/No-Go Pilot

Before committing multi-hour GPU budgets or pausing PR #11, run one self-contained pilot on **`orchestrator_dev_val`** (`30` `jar_3d` + `20` `kubri_2d` = `50` scenes, `Qwen/Qwen3-VL-30B-A3B-Instruct` BF16 on 1x H100 80GB via PyTorch `register_forward_hook` on `Qwen3VLMoeTextSparseMoeBlock` gates):

### Pilot Sweep Matrix ($K = 5$ agents per scene unless noted)
1. **Control A (`1x_greedy`):** $\sigma_{\text{route}} = 0.0, T_{\text{out}} = 0.0$, $K = 1$ (50 calls)
2. **Control B (`5x_temp_0.7`):** $\sigma_{\text{route}} = 0.0, T_{\text{out}} = 0.7$, $K = 5$ (250 calls)
3. **Routing Sweep (`5x_route_sigma`):** $\sigma_{\text{route}} \in \{0.15, 0.30, 0.50, 0.75, 1.00\}$, $T_{\text{out}} = 0.0$, `selection_only = True`, $K = 5$ (1,250 calls; start with 10 scenes at `0.50` to sanity-check expert flip rate & `selection_only` vs `full_logit` first)
4. **Expert Dropout Control (`5x_drop_p`):** $p_{\text{drop}} \in \{0.10, 0.25\}$, $T_{\text{out}} = 0.0$, $K = 5$ (500 calls)

*Total pilot budget:* ~2,050 short generations (~30–45 min on 1x H100 80GB; can start with a 10-scene 5-minute smoke pass to calibrate the $\sigma_{\text{route}}$ range so we don't waste calls on $\sigma$ that flips 0% or 95% of experts).

### Pre-Registered Go/No-Go Gates

All three gates must pass to proceed to Parts 1–3:

| Gate | Metric | Pass Criterion |
| --- | --- | --- |
| **Gate 1 — Coherence under Circuit Diversity** | Valid `FINAL_COUNT` rate & top-$k$ expert flip rate | At least one $\sigma_{\text{route}} > 0$ (or $p_{\text{drop}} > 0$) achieves **$\ge 95\%$ valid parses** while maintaining **mean Jaccard expert distance $D_{\text{expert}} \in [0.15, 0.65]$**. |
| **Gate 2 — Error Decorrelation** | Mean pairwise Pearson $r$ of signed $\log_{10}$ errors across the $K = 5$ agents | Strictly lower than `5x_temp_0.7` by **$\Delta r \ge 0.08$** on at least one domain (`jar_3d` or `kubri_2d`) without increasing global `|bias|` by $> 0.02$ log10. |
| **Gate 3 — Wisdom-of-Crowds Accuracy Win** | Mean squared $\log_{10}$ error (SLE) of `log10`-median aggregate | Best routing arm (homogeneous $\sigma^*$ or heterogeneous replay mix from the sweep) beats **both** `1x_greedy` AND `5x_temp_0.7` by **$\ge 0.002$ SLE** (or **$\ge 8\%$ relative reduction**) on `orchestrator_dev_val`. |

- **If Gates 1–3 pass:** Scale immediately to Parts 1–3 below.
- **If any gate fails:** Stop cleanly with a sharp 30-minute diagnostic finding (comparing internal MoE routing vs. output temperature) and ship PR #11 on schedule before the Dec 13 cutoff.

---

## 6. Full 3-Part Study + Halo Post-Training (Only If Stage 0 Passes)

### Part 1 — Homogeneous vs. Heterogeneous Routing Crowd (Held-Out Confirmatory)
Evaluate on untouched `confirmatory` ($N = 100$ jars), `ood_transfer` ($N = 40$ jars), and `kubricount_transfer` ($N = 50$), 3 seeds each, comparing 5 equal-budget arms (fixed prompt):
1. `1_greedy` ($\sigma = 0, T_{\text{out}} = 0$)
2. `5_temp` ($\sigma = 0, T_{\text{out}} = 0.7$)
3. `5_route_homo` (best single $\sigma^*$ from dev, $T_{\text{out}} = 0$)
4. `5_route_hetero` (heterogeneous perturbation schedule $[\sigma_1, \dots, \sigma_5]$ fit on dev, e.g. anchor `0.0` + increasing routing radii, $T_{\text{out}} = 0$)
5. `oracle_closest_copy` (take the agent closest to ground truth on each scene, copy its $\sigma$ to all 5 agents — direct test of heterogeneous crowd vs. copying the winning single parameter)

### Part 2 — Mechanism & Consistency Analysis
Test the exact structural questions from our original study:
- Does $\sigma_{\text{route}}$ systematically shift signed bias, dispersion (`q90 - q10`), and overcount rate across scenes (fixed-effects hurdle model)?
- **Circuit-to-Crowd Curve:** Plot `D_expert (Jaccard)` vs. `pairwise error correlation r` vs. `validity %` vs. `5-call SLE` across $\sigma_{\text{route}}$, overlaid directly against the output-temperature curve $T_{\text{out}} \in \{0.0, 0.3, 0.7, 1.0, 1.3\}$.

### Part 3 — Halo Post-Training (`ft-hf` Submission Path)
Two clean, Halo-native RL options (choose based on remaining time before Dec 13, 11:59 PM PT):
- **Option 3A (Fastest, zero Halo-core edits):** Train a lightweight `Qwen/Qwen3-4B-Instruct-2507` policy with Halo Async-GRPO to either (i) allocate the per-turn routing scale $\sigma_{\text{route}}$ and aggregate the $K$ routing-diverse traces, or (ii) perform single-turn confidence-aware synthesis over the $K = 5$ fixed-prompt routing-diverse sub-network traces.
- **Option 3B (Most novel — "Training a Crowd Inside One MoE"):** On `Qwen/Qwen3-30B-A3B-Instruct-2507` (fully supported in Halo with EP + LoRA + vLLM weight sync), post-train the MoE router / expert adapters with Halo GRPO so the routing distribution maximizes crowd accuracy directly.
