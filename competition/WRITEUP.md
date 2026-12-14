# One MoE Contains the Wisdom of the Crowd

Team lead: @MohammadESteitieh

> **TL;DR:** A single Mixture-of-Experts (MoE) model already contains a "wisdom of the crowd." By keeping decoding greedy and adding a small, fixed random bias to the router logits on each pass, every forward pass recruits a slightly different subset of experts. Taking the median across these internal sub-networks cuts counting error on 190 held-out 2D and 3D visual counting tasks by **26.9%** compared to standard temperature sampling (drawing multiple answers by adding randomness to output tokens; `p < 0.001`) and **32.7%** compared to a single greedy pass (`p < 0.001`). On unseen container and object geometries (out-of-distribution tests), standard temperature sampling makes error **49.7% worse** than greedy decoding, while router perturbation reduces it by **48.6%** (`p < 0.001`). We then post-train a lightweight 4B visual **decision model** with offline GRPO to inspect each image up front and choose how many internal passes to run, spending fewer passes on easy tasks and scaling up on hard ones. We believe this approach could be used as a form of adaptive thinking on problems where model diversity is needed under strict compute and memory constraints.

---

## 1. What we did and why

We study **2D and 3D visual counting tasks**: estimating how many objects appear in an image, such as jellybeans packed inside an occluded 3D glass jar or cluttered objects arranged in a 2D pile. When a vision-language model (VLM) answers these tasks in a single deterministic pass, its estimates have high variance. The usual fix is **temperature sampling**, which runs the model multiple times with output randomness and takes the median. The problem is that token-level randomness mostly changes phrasing without introducing true diversity to the guesses. On 3D tasks with unseen container shapes and object layouts, we find that temperature sampling actually *increases* error by **49.7%** over a greedy pass.

Sparse MoE models offer an architectural alternative. Because each MoE layer routes every token to a fraction of its experts, a single set of weights already contains many distinct expert combinations. We test two ideas on our 2D and 3D counting benchmark:

1. **Internal MoE crowds:** Instead of sampling output tokens, keep decoding strictly greedy (`T = 0`) and give each virtual crowd member a small, persistent Gaussian bias on its MoE router logits. Each pass becomes a sub-network whose errors partially cancel under median aggregation analogous to what happens in wisdom of the crowd in people and agent swarms. This is achieved without retraining the model or loading multiple models into memory.
2. **Adaptive crowd sizing via decision models:** Easy counting tasks only need a single greedy pass, while more difficult tasks (typically denser packings) benefit from larger ensembles. We train a 4B visual **decision model** via offline GRPO to look at the image and the prompt first to estimate task difficulty and then allocate the number of experts, the "crowd", per input.

**How this differs from prior work:**
- *One model instead of many:* Prior "wisdom of LLM crowds" papers (*Symbolic MoE*, 2025; *ThinkTank-ME*, 2026) combine answers from *separate* models. We elicit diversity from one MoE model, lowering the memory footprint.
- *Router diversity instead of token randomness:* Prior single-model crowd studies (*Probing LLM World Models*, 2025) rely on output temperature sampling, where samples tend to repeat the same systematic errors. Persistent router perturbation at `T = 0` decorrelates those errors, most clearly on unseen visual geometries where temperature sampling fails.

**Potential applications:** We believe this approach could translate to applications where a single visual estimate is noisy but running swarms is too memory intensive. Examples of such settings could include: industrial quality inspections, warehouse inventory tallies, and agricultural yield estimations.

---

## 2. Method

### 2.1 Persistent MoE Router Perturbation

We test the internal-crowd mechanism on `Qwen/Qwen3-VL-30B-A3B-Instruct`, a sparse MoE VLM with `128` experts per layer (`top_k = 8` experts active per token). To form a crowd of size $K$, we generate one Gaussian bias vector $b^{(\ell, m)}$ per MoE layer $\ell$ and crowd member $m$ before generation, scaled by a perturbation strength $\sigma = 0.30$ times the per-token standard deviation of the unperturbed router logits $z^{(\ell)}$. This bias is held throughout the pass.

We then:

1. **Select experts:** pick the top-8 expert indices from $z^{(\ell)} + b^{(\ell, m)}$.
2. **Compute weights:** calculate the softmax gating weights using the *original, unperturbed* logits $z^{(\ell)}$ on those 8 chosen experts.

All baselines share the exact same weights, 768x768 image resolution, and volumetric counting prompt. The final count is the **median** of the $K$ predictions.

### 2.2 Visual Decision Model via Offline GRPO

We use a multimodal **decision model** (`Qwen/Qwen3-VL-4B-Instruct` with LoRA rank `32`, alpha `64`), post-trained using **White Circle Halo's offline GRPO trainer** (run in vision-language model mode). The experiment runs with the following parameters.

- **Decision interface:** Before running the 30B estimator, the 4B decision model inspects the image and the prompt and outputs a short JSON object containing a confidence score $c \in [0, 1]$.
- **Crowd-size mapping:** Confidence maps deterministically to crowd size:
  $$K(c) = \max\!\left(1,\; \left\lceil (1 - c) \cdot K_{\text{cap}} \right\rceil\right)$$
  When $K(c) = 1$, we run one 30B pass. When $K(c) \ge 2$, we run $K(c)$ router-perturbed passes ($\sigma = 0.30, T = 0$) and take the median. We evaluate two budget caps: **$K_{\text{cap}} = 16$** (the number of disjoint 8-expert groups inside 128 experts) and **$K_{\text{cap}} = 5$** (matching our 5-pass baselines).
- **Counterfactual offline GRPO training:** We build full-spectrum counterfactual action groups per training image spanning $K \in \{1, 2, 3, 5, 8, 11, 14, 16\}$ (for $K_{\text{cap}} = 16$) and $K \in \{1, 2, 3, 4, 5\}$ (for $K_{\text{cap}} = 5$). Each candidate crowd size is scored by its unbiased expected counting error minus a calibrated compute penalty. The penalty was calibrated strictly on validation.

### 2.3 Benchmark and Metrics

Our benchmark (`Riseify/halo-counting-orchestrator-520`) contains **520 unique visual counting tasks** across two domains: custom Blender 3D glass jars filled with jellybeans (330 tasks) and 2D cluttered object piles from `KubriCount` (190 tasks). An overlap and perceptual-hash audit confirmed zero shared items and zero near-duplicates across all 45,600 train-vs-test pairs.

- **Training and validation:** `240` training tasks (`120` 3D jars + `120` 2D objects) and `50` validation tasks (`30` 3D + `20` 2D) used exclusively for hyperparameter tuning and checkpoint selection.
- **Held-out test set (`190` tasks):** Never used during tuning or training, split into three groups to test both in-domain accuracy and generalization:
  1. **In-domain 3D jars (`100` tasks):** Glass jars drawn from the same distribution as training.
  2. **Out-of-distribution 3D jars (`40` tasks):** Unseen container shapes, fill levels, and object shapes absent from training.
  3. **2D cluttered objects (`50` tasks):** `KubriCount` 2D object piles.

**Metrics:**
- **Mean SLE (Squared Log Error):** $(\log_{10} \hat{y} - \log_{10} y)^2$. Measures counting error relative to item count.
- **MAE (Mean Absolute Error):** Average item-count error $|\hat{y} - y|$.
- **Avg Calls:** Mean number of 30B passes per task.

---

## 3. Results

### 3.1 Mechanism Pilot

Before running the full benchmark, we tested router perturbation on the 50 validation tasks (`Modal`, 8x H100) against greedy decoding, temperature sampling, and an ablation for the noise parameter:

| Method | Valid | Mean SLE ↓ | MAE ↓ | Takeaway |
| --- | ---: | ---: | ---: | --- |
| `1x Greedy` (`T=0`) | 100% | 0.03076 | 33.88 | High-variance single-pass baseline |
| `5x Temp` (`T=0.7`) | 100% | 0.02507 | 32.84 | Standard token sampling |
| **`5x Routed` ($\sigma=0.30$)** | **100%** | **0.02035** | **29.74** | **Best trade-off: -18.8% SLE vs. temp (`p = 0.019`), -33.8% vs. greedy** |
| `5x Routed` ($\sigma=0.50$, weights perturbed) | 99.6% | 0.03225 | 32.94 | Perturbing softmax weights hurts (+23.7% worse than selection-only at same $\sigma$) |
| `5x Routed` ($\sigma=1.00$) | 91.6% | 0.04093 | 33.73 | Excessive router noise breaks formatting and accuracy |

**Result:** Keeping the weights unperturbed at $\sigma = 0.30$ preserves all valid outputs while beating temperature sampling. On this validation set, routing only the hardest 30% of tasks to 5 passes already matches full 5-pass accuracy at 56% fewer calls. This result motivates a visual decision model experiment for routing.

---

### 3.2 Part 1: Internal MoE Crowds on the Held-Out Test Set (`N = 190`)

We evaluated all 480 train, validation, and test tasks up to $K = 16$ on NVIDIA H200s (published at `MESteitieh/halo-moe-jev-rollout-bank`). On the **190 held-out test tasks**:

| Method | Avg 30B Calls ↓ | In-Domain 3D Jars (`N=100`) SLE ↓ | OOD 3D Jars (`N=40`) SLE ↓ | 2D Objects (`N=50`) SLE ↓ | **Overall (`N=190`) SLE ↓** | **Overall MAE ↓** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1x Greedy` | 1.00 | 0.04349 | 0.02621 | 0.04085 | 0.03916 | 37.70 |
| `5x Temp` (`T=0.7`) | 5.00 | 0.03436 | 0.03925 | 0.03696 | 0.03607 | 37.37 |
| **`5x Routed` ($\sigma=0.30$)** | 5.00 | **0.02820** | **0.02115** | 0.03746 | **0.02915** | **32.67** |
| **`16x Routed` ($\sigma=0.30$)** | 16.00 | **0.02691** | **0.02019** | **0.03023** | **0.02637** | **32.39** |

![MoE Crowd Scaling across 190 held-out tasks](results/jev_moe_grpo/figures/fig1_moe_crowd_scaling.png)

*Figure 1: Mean SLE as crowd size $K$ increases from 1 to 16 across the validation and held-out splits. Each curve shows how median error drops as more internal MoE sub-networks are aggregated.*

**Main findings:**
1. **Increased accuracy paired with increased efficiency:** At 5 passes per task, `5x Routed` reduces overall SLE by **19.2%** vs. `5x Temp` (`0.02915` vs. `0.03607`, paired Wilcoxon `p < 0.001`; exact `p = 0.00015`) and lowers MAE by **4.7 items** (`32.67` vs. `37.37`).
2. **Gains persisted up to $K = 16$:** Scaling to 16 routed passes cuts overall SLE by **26.9%** vs. `5x Temp` (`p < 0.001`) and **32.7%** vs. `1x Greedy` (`p < 0.001`), adding another **19.3%** error reduction on 2D object piles over `5x Routed` (`p = 0.0056`).
3. **Robustness under task shift:** On unseen 3D jar geometries (`N = 40`), temperature sampling degrades error by **+49.7%** over greedy (`0.03925` vs. `0.02621`). Persistent router crowds reverse this failure, cutting error by **46.1%** at $K = 5$ (`p < 0.001`) and **48.6%** at $K = 16$ (`p < 0.001`) relative to temperature sampling.

---

### 3.3 Part 2: Adaptive Crowd Sizing with the Decision Model (`N = 190` x 3 Seeds)

We evaluate the 4B visual decision model before and after offline GRPO across all 190 held-out tasks (3 random seeds = 570 episodes per row). Checkpoints were selected strictly on the 50 validation tasks before inspecting held-out scores: Epoch 2 won for $K_{\text{cap}} = 16$ (`dev_val` SLE improved from `0.02119` to `0.01993`, beating fixed `5x Routed` `0.02035`), and Epoch 1 won for $K_{\text{cap}} = 5$ (`dev_val` SLE improved from `0.02177` to `0.02074`).

| Method | Avg 30B Calls ↓ | In-Domain 3D Jars (`N=100`) SLE ↓ | OOD 3D Jars (`N=40`) SLE ↓ | 2D Objects (`N=50`) SLE ↓ | **Overall (`N=190`) SLE ↓** | **Overall MAE ↓** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1x Greedy` (floor) | 1.00 | 0.04349 | 0.02621 | 0.04085 | 0.03916 | 37.70 |
| `5x Temp` (`T=0.7`) | 5.00 | 0.03436 | 0.03925 | 0.03696 | 0.03607 | 37.37 |
| `5x Routed` (fixed) | 5.00 | 0.02820 | 0.02115 | 0.03746 | 0.02915 | 32.67 |
| `16x Routed` (ceiling) | 16.00 | 0.02691 | 0.02019 | 0.03023 | 0.02637 | 32.39 |
| Base Decision Model ($K_{\text{cap}}=5$) | 1.83 | 0.03168 | 0.02385 | 0.03536 | 0.03100 | 34.12 |
| **GRPO Decision Model ($K_{\text{cap}}=5$)** | **2.97** | **0.03048** | **0.02188** | 0.03808 | **0.03067** | **33.60** |
| Base Decision Model ($K_{\text{cap}}=16$) | 3.58 | 0.03007 | 0.02192 | 0.03236 | 0.02896 | 33.36 |
| **GRPO Decision Model ($K_{\text{cap}}=16$)** | **6.29** | **0.02801** | **0.02154** | 0.03666 | **0.02893** | **32.77** |

![Accuracy vs. Compute Trade-Off on 190 Held-Out Tasks](results/jev_moe_grpo/figures/fig2_jev_pareto_frontier.png)

*Figure 2: Mean SLE vs. average 30B MoE passes per task across all 190 held-out tasks (3 seeds). Both decision models beat temperature sampling and single-pass greedy decoding while operating far below the 16-pass compute ceiling.*

![Held-Out Error Across In-Domain 3D Jars, Unseen 3D Jars, and 2D Objects](results/jev_moe_grpo/figures/fig3_heldout_domain_breakdown.png)

*Figure 3: Per-domain held-out error across in-domain 3D jars, unseen 3D jars (OOD), and 2D cluttered objects.*

**Main findings:**
- **Modest significant gains:** Post-trained with White Circle Halo's offline GRPO trainer, the $K_{\text{cap}} = 16$ decision model reaches **0.02893 SLE** (`32.77` MAE) at `6.29` average calls, cutting error by **19.8%** vs. `5x Temp` (`p = 0.005`) and **26.1%** vs. `1x Greedy` (`p < 0.001`) while using **61% fewer passes** than `16x Routed`. The budget-capped $K_{\text{cap}} = 5$ model reaches **0.03067 SLE** (`33.60` MAE) at just `2.97` average calls, beating `5x Temp` by **15.0%** (`p = 0.030`) with **41% less compute**.
- **Consistent improvement over the base decision model on 3D counting and validation:** On validation, GRPO improved SLE by **5.9%** for $K_{\text{cap}} = 16$ (`0.02119` to `0.01993`, beating fixed `5x Routed`) and **4.7%** for $K_{\text{cap}} = 5$ (`0.02177` to `0.02074`). Across all **held-out 3D jars**, GRPO cut error over the base decision model by **5.7%** for $K_{\text{cap}} = 16$ (`0.02774` to `0.02616`, including `-6.9%` in-domain) and **4.8%** for $K_{\text{cap}} = 5$ (`0.02944` to `0.02802`, including `-8.3%` on unseen OOD jars), while lowering 3D jar MAE by **6.2 items** compared to `5x Temp` (`48.22` to `42.02`). Across all held-out tasks, GRPO also lowered overall MAE in both caps (`33.36` to `32.77` and `34.12` to `33.60`).
- **Learned difficulty-aware allocation:** Both GRPO models maintained **valid JSON** across all episodes and learned domain based routing from vision alone: the $K_{\text{cap}} = 16$ model allocates `7.02` passes to in-domain 3D jars and `7.40` passes to unseen 3D jars (`0%` single-pass), while dropping to `3.96` passes on 2D object tasks (`24%` routed directly to `K = 1`). Similarly, the $K_{\text{cap}} = 5$ model spends `3.30` to `3.55` passes on 3D jars vs. `1.86` passes on 2D objects.
- **Trade-off vs. the base decision model:** Even before RL, the zero-shot 4B base decision model proved surprisingly strong (`0.02896` SLE at `3.58` calls for $K_{\text{cap}} = 16$). On the 190 held-out tasks, GRPO traded higher compute on 3D jars for sharper 3D accuracy (`-6.9%` in-domain SLE, `-0.59` overall MAE), while slightly under-allocating compute on the hardest 2D tasks.

---

## 4. How to reproduce

```bash
git clone https://github.com/MohammadESteitieh/halo.git
cd halo
git checkout exp/moe-routing-crowd

# 1. Mechanism pilot on validation (50 tasks, 8x H100 via Modal):
modal run competition/temp_alloc/compute/modal_moe_pilot.py \
  --split orchestrator_dev_val --shard-count 8 \
  --output-dir competition/results/moe_routing_stage0/dev_val_50

# 2. Build the 480-task 30B rollout bank (or load public MESteitieh/halo-moe-jev-rollout-bank):
python3 -m competition.temp_alloc.moe_routing.build_rollout_bank \
  --num-workers 8 --k-route 16 --k-temp 5 --sigma-route 0.30 \
  --download-hf-dataset --output-dir /outputs/rollout_bank --resume

# 3. Build counterfactual offline GRPO training data (orchestrator_train only):
python3 -m competition.temp_alloc.moe_routing.jev_pipeline build-counterfactual \
  --rollout-bank MESteitieh/halo-moe-jev-rollout-bank \
  --split orchestrator_train --k-cap 16 --lambda-compute 0.0015 --n-boot 128 \
  --download-hf-dataset --output-jsonl /tmp/jev_k16_train.jsonl

# 4. Train the 4B decision model LoRA with stock White Circle Halo offline GRPO
#    (container: public.ecr.aws/whitecircle/halo:hopper-1.3.0):
torchrun --nproc_per_node=1 scripts/training/grpo/offline.py \
  competition/temp_alloc/configs/jev_offline_grpo_k16.yaml

# 5. Evaluate the published LoRA adapter on all 190 held-out tasks (3 seeds, 1 GPU, ~5.5 min):
python3 -m competition.temp_alloc.moe_routing.jev_pipeline eval \
  --label halo_grpo_jev_k16 \
  --model Qwen/Qwen3-VL-4B-Instruct \
  --adapter-path MESteitieh/qwen3-vl-4b-jev-moe-router-lora \
  --rollout-bank MESteitieh/halo-moe-jev-rollout-bank \
  --k-cap 16 --lambda-compute 0.0015 --seeds 0,1,2 \
  --download-hf-dataset --output-dir /tmp/halo_eval/jev_k16
```

---

## 5. Third-party materials

- **30B MoE VLM estimator:** `Qwen/Qwen3-VL-30B-A3B-Instruct` (HF rev `9c4b90e1e4ba969fd3b5378b57d966d725f1b86c`)
- **4B VLM decision model:** `Qwen/Qwen3-VL-4B-Instruct` (HF rev `ebb281ec70b05090aa6165b016eac8ec08e71b17`)
- **Earlier Phase 5 text-only baseline:** `Qwen/Qwen3-4B-Instruct-2507` (HF rev `cdbee75f17c01a7cc42f958dc650907174af0554`)
- **2D counting dataset:** `liuchang666/KubriCount` (HF rev `74c5b85bc3119dadb689c40c485187372a42ece9`)
- **3D jar renderer:** Blender `4.3.0` (packaged in `Riseify/halo-counting-orchestrator-520`)
- **Post-training framework:** White Circle Halo `1.3.0` (commit `d18283633f241412d888c2d9a3c3858698be38bd`, `peft 0.22.0`, `transformers 5.24.1`)

---

## 6. Platforms used

| Platform | Workload | Hardware | Compute / Calls |
| --- | --- | --- | --- |
| **Hugging Face Jobs** | 480-task 30B rollout bank + 4B decision model offline GRPO + 190-task 3-seed eval | 2x `h200x8` + `h200` | `21.2 H200-hrs` (`14.1` rollout bank / `9,360` passes + `7.1` GRPO & eval) |
| **Modal** | Mechanism pilot (validation, 10 arms) | 8x H100 80GB | `2.71 H100-hrs`, `2,300` passes |
| **Google Cloud (GCE & Vertex AI)** | Earlier Phase 3 to 5 baselines, leakage audit, and text-only RL reference | 1x H100 + 1x A100 Spot | `~9.5 GPU-hrs`, `39,775` passes |
| **Hugging Face Hub & Spaces** | Public rollout dataset (`MESteitieh/halo-moe-jev-rollout-bank`), decision model LoRA (`MESteitieh/qwen3-vl-4b-jev-moe-router-lora`), static writeup Space | CPU / Static Space | Hosting & distribution |
| **White Circle Halo** | Stock offline GRPO trainer (`scripts/training/grpo/offline.py`, vision-language mode) | Run on HF Jobs H200 | Training harness (`hopper-1.3.0`) |

---

## 7. Limits

- **Residual occlusion bias:** Internal MoE crowds reduce variance and moderate bias, but a "crowd" of unchanged estimators did not remove undercounting when objects are hidden behind other objects.
- **Exploration sensitivity in offline RL:** On our 190 held-out tasks the zero-shot 4B base decision model already achieved strong efficiency (`3.58` calls), leaving narrower room for overall compute reduction beyond improved 3D jar accuracy. This improvement came at the cost of extra passes, as expected. 
- **Single MoE architecture tested:** We tested one sparse MoE VLM and one 4B decision model. Generalization to other MoE architectures and other multimodal benchmarks remains future work.
