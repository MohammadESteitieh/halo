"""Exact analytical without-replacement pilot replay, baselines, and 5-fold CV."""

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.model_selection import KFold

from competition.temp_alloc.serving.client import canonical_temperature
from competition.temp_alloc.serving.parser import compute_fallback_count


@dataclass(frozen=True, slots=True)
class PilotDataset:
    """Tensorized pilot draw matrix aligned by scene, grid temperature, and draw index."""

    scene_ids: tuple[str, ...]
    truths: np.ndarray  # shape (S,)
    grid: tuple[float, ...]  # length G
    draws: np.ndarray  # shape (S, G, D), NaN for invalid draws
    fallback_count: float


@dataclass(frozen=True, slots=True)
class AllocationReplayStats:
    """Exact without-replacement expected performance for one 5-call multiset."""

    multiset: tuple[int, ...]
    temperatures: tuple[float, ...]
    is_shared: bool
    mean_sle: float
    rmse_log10: float
    mean_mae_beans: float
    fallback_rate: float
    complete_case_sle: float | None
    complete_case_scenes: int
    scene_sle: np.ndarray  # shape (S,)
    scene_mae_beans: np.ndarray  # shape (S,)
    scene_fallback_prob: np.ndarray  # shape (S,)


@dataclass(frozen=True, slots=True)
class BaselineReplayStats:
    """Exact analytical baseline summary across pilot scenes."""

    name: str
    calls_per_scene: int
    mean_sle: float
    rmse_log10: float
    mean_mae_beans: float
    fallback_rate: float
    scene_sle: np.ndarray
    scene_mae_beans: np.ndarray
    scene_fallback_prob: np.ndarray
    selected_temperature: float | None = None


@dataclass(frozen=True, slots=True)
class CrossValidationFold:
    """One held-out scene fold from 5-fold CV on dev_pilot."""

    fold_idx: int
    train_size: int
    val_size: int
    selected_multiset: tuple[int, ...]
    selected_multiset_temps: tuple[float, ...]
    selected_shared_temp: float
    val_multiset_sle: float
    val_shared_sle: float


@dataclass(frozen=True, slots=True)
class PilotReplaySummary:
    """Complete exact pilot replay output across all 126 multisets, baselines, and 5-fold CV."""

    grid: tuple[float, ...]
    num_scenes: int
    draws_per_temp: int
    fallback_count: float
    allocations: tuple[AllocationReplayStats, ...]
    best_multiset: AllocationReplayStats
    best_shared: AllocationReplayStats
    baselines: dict[str, BaselineReplayStats]
    oracle_selection_probs: dict[float, float]
    cv_folds: tuple[CrossValidationFold, ...]
    cv_multiset_sle: float
    cv_shared_sle: float
    optimism_multiset: float
    optimism_shared: float


def enumerate_multisets(n_grid: int = 5, swarm_size: int = 5) -> list[tuple[int, ...]]:
    """Return all ``C(n_grid + swarm_size - 1, swarm_size)`` allocation count tuples."""
    if n_grid < 1 or swarm_size < 1:
        raise ValueError("n_grid and swarm_size must be positive integers.")
    results: list[tuple[int, ...]] = []
    for bars in itertools.combinations(range(swarm_size + n_grid - 1), n_grid - 1):
        counts: list[int] = []
        prev = -1
        for pos in bars:
            counts.append(pos - prev - 1)
            prev = pos
        counts.append((swarm_size + n_grid - 1) - prev - 1)
        results.append(tuple(counts))
    return results


def multiset_to_temperatures(multiset: Sequence[int], grid: Sequence[float]) -> tuple[float, ...]:
    """Expand a count multiset ``(k_1, ..., k_G)`` into a sorted temperature tuple."""
    if len(multiset) != len(grid):
        raise ValueError(f"multiset length {len(multiset)} does not match grid length {len(grid)}.")
    temps: list[float] = []
    for count, temp in zip(multiset, grid, strict=True):
        temps.extend([float(temp)] * int(count))
    return tuple(sorted(temps))


def random_mix_multiset_weight(multiset: Sequence[int], n_grid: int = 5) -> float:
    """Exact probability weight ``5! / (prod_j k_j!) / (G^5 - G)`` for non-monotone tuples."""
    swarm_size = sum(multiset)
    if max(multiset) == swarm_size:
        return 0.0
    denom_tuples = (n_grid**swarm_size) - n_grid
    prod_fact = 1
    for count in multiset:
        prod_fact *= math.factorial(int(count))
    return (math.factorial(swarm_size) / prod_fact) / denom_tuples


def build_pilot_dataset(
    draw_records: Sequence[Mapping[str, Any]],
    scene_truths: Mapping[str, float | int],
    *,
    grid: Sequence[float] | None = None,
    fallback_count: float | None = None,
) -> PilotDataset:
    """Build a dense ``(S, G, D)`` pilot tensor from JSONL draw records and ground-truth counts."""
    if not draw_records:
        raise ValueError("draw_records must be non-empty.")
    scene_ids = tuple(sorted({str(rec["scene_id"]) for rec in draw_records}))
    missing_truths = [sid for sid in scene_ids if sid not in scene_truths]
    if missing_truths:
        raise ValueError(f"Missing ground-truth counts for scenes: {missing_truths[:5]}")
    truths = np.asarray([float(scene_truths[sid]) for sid in scene_ids], dtype=np.float64)
    if np.any(truths <= 0.0) or np.any(~np.isfinite(truths)):
        raise ValueError("All scene_truths must be finite and strictly positive.")

    resolved_grid = (
        tuple(sorted({canonical_temperature(float(rec["T"])) for rec in draw_records}))
        if grid is None
        else tuple(canonical_temperature(float(t)) for t in grid)
    )
    scene_to_idx = {sid: idx for idx, sid in enumerate(scene_ids)}
    temp_to_idx = {temp: idx for idx, temp in enumerate(resolved_grid)}

    by_cell: dict[tuple[int, int], list[tuple[int, float]]] = {}
    for rec in draw_records:
        sid = str(rec["scene_id"])
        temp = canonical_temperature(float(rec["T"]))
        if temp not in temp_to_idx:
            continue
        s_idx = scene_to_idx[sid]
        g_idx = temp_to_idx[temp]
        draw_idx = int(rec["draw_idx"])
        value = float(rec["parsed_count"]) if bool(rec.get("valid")) and rec.get("parsed_count") else np.nan
        by_cell.setdefault((s_idx, g_idx), []).append((draw_idx, value))

    expected_cells = len(scene_ids) * len(resolved_grid)
    if len(by_cell) != expected_cells:
        raise ValueError(
            f"Incomplete pilot grid: expected {expected_cells} (scene, T) cells, found {len(by_cell)}."
        )
    draws_per_temp = len(next(iter(by_cell.values())))
    if draws_per_temp < 5:
        raise ValueError(f"Need at least 5 draws per temperature for 5-call replay, got {draws_per_temp}.")

    draws = np.full((len(scene_ids), len(resolved_grid), draws_per_temp), np.nan, dtype=np.float64)
    for (s_idx, g_idx), items in by_cell.items():
        if len(items) != draws_per_temp:
            raise ValueError(
                f"Uneven draw count at scene_idx={s_idx}, grid_idx={g_idx}: {len(items)} != {draws_per_temp}."
            )
        items_sorted = sorted(items, key=lambda pair: pair[0])
        for pos, (_, val) in enumerate(items_sorted):
            draws[s_idx, g_idx, pos] = val

    fb = compute_fallback_count(truths) if fallback_count is None else float(fallback_count)
    return PilotDataset(
        scene_ids=scene_ids,
        truths=truths,
        grid=resolved_grid,
        draws=draws,
        fallback_count=fb,
    )


def _multiset_combo_indices(multiset: Sequence[int], draws_per_temp: int) -> np.ndarray:
    """Return index matrix of shape ``(prod C(D, k_j), sum(k_j))`` into flattened ``G * D`` draws."""
    per_temp_blocks: list[np.ndarray] = []
    for g_idx, count in enumerate(multiset):
        if count <= 0:
            continue
        if count > draws_per_temp:
            raise ValueError(f"Multiset entry {count} exceeds draws_per_temp={draws_per_temp}.")
        offset = g_idx * draws_per_temp
        combos = np.asarray(
            [tuple(offset + idx for idx in comb) for comb in itertools.combinations(range(draws_per_temp), count)],
            dtype=np.intp,
        )
        per_temp_blocks.append(combos)

    combined = per_temp_blocks[0]
    for block in per_temp_blocks[1:]:
        left_n = combined.shape[0]
        right_n = block.shape[0]
        left_tiled = np.repeat(combined, right_n, axis=0)
        right_tiled = np.tile(block, (left_n, 1))
        combined = np.concatenate([left_tiled, right_tiled], axis=1)
    return combined


def _score_subset_log10(
    vals_log10: np.ndarray,
    truth_log10: np.ndarray,
    truths: np.ndarray,
    fallback_log10: float,
    *,
    min_valid: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute scene-level exact mean SLE, MAE, fallback probability, and complete-case SLE."""
    is_valid = ~np.isnan(vals_log10)
    valid_count = is_valid.sum(axis=-1)
    vals_inf = np.where(is_valid, vals_log10, np.inf)
    sorted_vals = np.sort(vals_inf, axis=-1)

    med35 = sorted_vals[..., 1]
    med4 = 0.5 * (sorted_vals[..., 1] + sorted_vals[..., 2])
    med5 = sorted_vals[..., 2]
    agg_log10 = np.where(
        valid_count == 5,
        med5,
        np.where(
            valid_count == 4,
            med4,
            np.where(valid_count == 3, med35, fallback_log10),
        ),
    )
    sle = (agg_log10 - truth_log10[:, None]) ** 2
    mae = np.abs((10.0**agg_log10) - truths[:, None])
    is_complete = valid_count >= min_valid

    scene_sle = sle.mean(axis=-1)
    scene_mae = mae.mean(axis=-1)
    scene_fb = (~is_complete).mean(axis=-1)
    complete_counts = is_complete.sum(axis=-1)
    complete_sums = (sle * is_complete).sum(axis=-1)
    scene_complete_sle = np.where(complete_counts > 0, complete_sums / np.maximum(complete_counts, 1), np.nan)
    return scene_sle, scene_mae, scene_fb, scene_complete_sle


def _score_single_greedy(dataset: PilotDataset) -> BaselineReplayStats:
    """Compute exact expectation for 1 greedy call at the lowest grid temperature."""
    t0_idx = int(np.argmin(dataset.grid))
    draws_t0 = dataset.draws[:, t0_idx, :]  # (S, D)
    is_valid = ~np.isnan(draws_t0)
    est = np.where(is_valid, draws_t0, dataset.fallback_count)
    sle = (np.log10(est) - np.log10(dataset.truths)[:, None]) ** 2
    mae = np.abs(est - dataset.truths[:, None])
    scene_sle = sle.mean(axis=-1)
    scene_mae = mae.mean(axis=-1)
    scene_fb = (~is_valid).mean(axis=-1)
    mean_sle = float(scene_sle.mean())
    return BaselineReplayStats(
        name="1_greedy",
        calls_per_scene=1,
        mean_sle=mean_sle,
        rmse_log10=float(np.sqrt(mean_sle)),
        mean_mae_beans=float(scene_mae.mean()),
        fallback_rate=float(scene_fb.mean()),
        scene_sle=scene_sle,
        scene_mae_beans=scene_mae,
        scene_fallback_prob=scene_fb,
        selected_temperature=float(dataset.grid[t0_idx]),
    )


def _score_oracle_and_dev_selected(
    dataset: PilotDataset,
) -> tuple[BaselineReplayStats, dict[float, float], int]:
    """Compute exact analytical expectation for the 10-call oracle closest-guess baseline."""
    n_scenes, n_grid, draws_per_temp = dataset.draws.shape
    if draws_per_temp < 6:
        raise ValueError(
            f"oracle_closest_guess requires at least 6 draws per temperature, got {draws_per_temp}."
        )
    truth_log10 = np.log10(dataset.truths)
    fallback_log10 = math.log10(dataset.fallback_count)

    # Precompute Stage-2 expected SLE, MAE, and fallback prob for every (scene, T_j, held_out_draw_d).
    combo_masks = [
        np.asarray(list(itertools.combinations(range(draws_per_temp - 1), 5)), dtype=np.intp)
        for _ in range(draws_per_temp)
    ]
    stage2_sle = np.empty((n_scenes, n_grid, draws_per_temp), dtype=np.float64)
    stage2_mae = np.empty((n_scenes, n_grid, draws_per_temp), dtype=np.float64)
    stage2_fb = np.empty((n_scenes, n_grid, draws_per_temp), dtype=np.float64)

    draws_log10 = np.log10(dataset.draws)
    for hold_out in range(draws_per_temp):
        remaining = [idx for idx in range(draws_per_temp) if idx != hold_out]
        rem_idx = np.asarray(remaining, dtype=np.intp)[combo_masks[hold_out]]  # (C(D-1, 5), 5)
        for g_idx in range(n_grid):
            vals = draws_log10[:, g_idx, :][:, rem_idx]  # (S, C(D-1, 5), 5)
            s_sle, s_mae, s_fb, _ = _score_subset_log10(vals, truth_log10, dataset.truths, fallback_log10)
            stage2_sle[:, g_idx, hold_out] = s_sle
            stage2_mae[:, g_idx, hold_out] = s_mae
            stage2_fb[:, g_idx, hold_out] = s_fb

    # Enumerate all D^G Stage-1 draw tuples across the grid (8^5 = 32,768).
    stage1_grid = (
        np.asarray(np.meshgrid(*([np.arange(draws_per_temp)] * n_grid), indexing="ij"), dtype=np.intp)
        .reshape(n_grid, -1)
        .T
    )
    n_tuples = stage1_grid.shape[0]
    tuple_rows = np.arange(n_tuples, dtype=np.intp)
    grid_cols = np.arange(n_grid, dtype=np.intp)[None, :]

    oracle_scene_sle = np.empty(n_scenes, dtype=np.float64)
    oracle_scene_mae = np.empty(n_scenes, dtype=np.float64)
    oracle_scene_fb = np.empty(n_scenes, dtype=np.float64)
    selection_totals = np.zeros(n_grid, dtype=np.int64)
    t0_idx = int(np.argmin(dataset.grid))

    for s_idx in range(n_scenes):
        stage1_vals = draws_log10[s_idx, grid_cols, stage1_grid]  # (n_tuples, G)
        errs = np.abs(stage1_vals - truth_log10[s_idx])
        errs_safe = np.where(np.isnan(errs), np.inf, errs)
        all_failed = np.all(np.isinf(errs_safe), axis=1)
        # np.argmin breaks ties to the lowest index, matching lowest-T tie-break.
        chosen_g = np.where(all_failed, t0_idx, np.argmin(errs_safe, axis=1))
        chosen_d = stage1_grid[tuple_rows, chosen_g]
        selection_totals += np.bincount(chosen_g, minlength=n_grid)

        oracle_scene_sle[s_idx] = stage2_sle[s_idx, chosen_g, chosen_d].mean()
        oracle_scene_mae[s_idx] = stage2_mae[s_idx, chosen_g, chosen_d].mean()
        oracle_scene_fb[s_idx] = stage2_fb[s_idx, chosen_g, chosen_d].mean()

    total_selections = float(selection_totals.sum())
    selection_probs = {
        float(temp): float(selection_totals[g_idx] / total_selections)
        for g_idx, temp in enumerate(dataset.grid)
    }
    modal_g_idx = int(np.argmax(selection_totals))
    mean_sle = float(oracle_scene_sle.mean())
    oracle_stats = BaselineReplayStats(
        name="oracle_closest_guess",
        calls_per_scene=n_grid + 5,
        mean_sle=mean_sle,
        rmse_log10=float(np.sqrt(mean_sle)),
        mean_mae_beans=float(oracle_scene_mae.mean()),
        fallback_rate=float(oracle_scene_fb.mean()),
        scene_sle=oracle_scene_sle,
        scene_mae_beans=oracle_scene_mae,
        scene_fallback_prob=oracle_scene_fb,
        selected_temperature=None,
    )
    return oracle_stats, selection_probs, modal_g_idx


def _run_pilot_cv(
    allocations: Sequence[AllocationReplayStats],
    n_scenes: int,
    *,
    n_folds: int = 5,
    cv_seed: int = 0,
) -> tuple[tuple[CrossValidationFold, ...], float, float]:
    """Run K-fold scene cross-validation comparing best multiset vs best shared temperature."""
    if n_scenes < n_folds:
        raise ValueError(f"Need at least {n_folds} scenes for {n_folds}-fold CV, got {n_scenes}.")
    sle_matrix = np.stack([alloc.scene_sle for alloc in allocations], axis=1)  # (S, 126)
    shared_indices = [idx for idx, alloc in enumerate(allocations) if alloc.is_shared]

    splitter = KFold(n_splits=n_folds, shuffle=True, random_state=cv_seed)
    folds: list[CrossValidationFold] = []
    val_multi_losses: list[np.ndarray] = []
    val_shared_losses: list[np.ndarray] = []

    for fold_idx, (train_idx, val_idx) in enumerate(splitter.split(np.arange(n_scenes))):
        train_means = sle_matrix[train_idx].mean(axis=0)
        best_multi_idx = int(np.argmin(train_means))
        best_shared_pos = int(np.argmin(train_means[shared_indices]))
        best_shared_idx = shared_indices[best_shared_pos]

        val_multi = sle_matrix[val_idx, best_multi_idx]
        val_shared = sle_matrix[val_idx, best_shared_idx]
        val_multi_losses.append(val_multi)
        val_shared_losses.append(val_shared)

        folds.append(
            CrossValidationFold(
                fold_idx=fold_idx,
                train_size=int(len(train_idx)),
                val_size=int(len(val_idx)),
                selected_multiset=allocations[best_multi_idx].multiset,
                selected_multiset_temps=allocations[best_multi_idx].temperatures,
                selected_shared_temp=allocations[best_shared_idx].temperatures[0],
                val_multiset_sle=float(val_multi.mean()),
                val_shared_sle=float(val_shared.mean()),
            )
        )

    cv_multi_sle = float(np.concatenate(val_multi_losses).mean())
    cv_shared_sle = float(np.concatenate(val_shared_losses).mean())
    return tuple(folds), cv_multi_sle, cv_shared_sle


def compute_exact_pilot_replay(
    dataset: PilotDataset,
    *,
    swarm_size: int = 5,
    n_folds: int = 5,
    cv_seed: int = 0,
    scene_batch_size: int = 16,
) -> PilotReplaySummary:
    """Analytically score all ``C(G + 4, 5)`` multisets, baselines, and 5-fold CV on ``dev_pilot``."""
    if swarm_size != 5:
        raise ValueError(f"Exact replay currently implements 5-call swarms, got swarm_size={swarm_size}.")
    n_scenes, n_grid, draws_per_temp = dataset.draws.shape
    multisets = enumerate_multisets(n_grid=n_grid, swarm_size=swarm_size)

    flat_log10 = np.log10(dataset.draws).reshape(n_scenes, n_grid * draws_per_temp)
    truth_log10 = np.log10(dataset.truths)
    fallback_log10 = math.log10(dataset.fallback_count)

    allocations: list[AllocationReplayStats] = []
    for multiset in multisets:
        combo_idx = _multiset_combo_indices(multiset, draws_per_temp)
        scene_sle = np.empty(n_scenes, dtype=np.float64)
        scene_mae = np.empty(n_scenes, dtype=np.float64)
        scene_fb = np.empty(n_scenes, dtype=np.float64)
        scene_cc_sle = np.empty(n_scenes, dtype=np.float64)

        for start in range(0, n_scenes, scene_batch_size):
            end = min(n_scenes, start + scene_batch_size)
            vals = flat_log10[start:end][:, combo_idx]
            b_sle, b_mae, b_fb, b_cc = _score_subset_log10(
                vals,
                truth_log10[start:end],
                dataset.truths[start:end],
                fallback_log10,
            )
            scene_sle[start:end] = b_sle
            scene_mae[start:end] = b_mae
            scene_fb[start:end] = b_fb
            scene_cc_sle[start:end] = b_cc

        valid_cc = ~np.isnan(scene_cc_sle)
        cc_scenes = int(np.sum(valid_cc))
        cc_sle = float(scene_cc_sle[valid_cc].mean()) if cc_scenes > 0 else None
        mean_sle = float(scene_sle.mean())
        allocations.append(
            AllocationReplayStats(
                multiset=multiset,
                temperatures=multiset_to_temperatures(multiset, dataset.grid),
                is_shared=(max(multiset) == swarm_size),
                mean_sle=mean_sle,
                rmse_log10=float(np.sqrt(mean_sle)),
                mean_mae_beans=float(scene_mae.mean()),
                fallback_rate=float(scene_fb.mean()),
                complete_case_sle=cc_sle,
                complete_case_scenes=cc_scenes,
                scene_sle=scene_sle,
                scene_mae_beans=scene_mae,
                scene_fallback_prob=scene_fb,
            )
        )

    best_multiset = min(allocations, key=lambda item: item.mean_sle)
    shared_allocs = [alloc for alloc in allocations if alloc.is_shared]
    best_shared = min(shared_allocs, key=lambda item: item.mean_sle)

    # Baselines: 1_greedy, 5_greedy, random_mix, oracle_closest_guess, dev_selected.
    single_greedy = _score_single_greedy(dataset)
    t0_idx = int(np.argmin(dataset.grid))
    five_greedy_alloc = next(alloc for alloc in allocations if alloc.multiset[t0_idx] == swarm_size)
    five_greedy = BaselineReplayStats(
        name="5_greedy",
        calls_per_scene=5,
        mean_sle=five_greedy_alloc.mean_sle,
        rmse_log10=five_greedy_alloc.rmse_log10,
        mean_mae_beans=five_greedy_alloc.mean_mae_beans,
        fallback_rate=five_greedy_alloc.fallback_rate,
        scene_sle=five_greedy_alloc.scene_sle,
        scene_mae_beans=five_greedy_alloc.scene_mae_beans,
        scene_fallback_prob=five_greedy_alloc.scene_fallback_prob,
        selected_temperature=float(dataset.grid[t0_idx]),
    )

    weights = [random_mix_multiset_weight(alloc.multiset, n_grid=n_grid) for alloc in allocations]
    rm_scene_sle = np.zeros(n_scenes, dtype=np.float64)
    rm_scene_mae = np.zeros(n_scenes, dtype=np.float64)
    rm_scene_fb = np.zeros(n_scenes, dtype=np.float64)
    for weight, alloc in zip(weights, allocations, strict=True):
        if weight == 0.0:
            continue
        rm_scene_sle += weight * alloc.scene_sle
        rm_scene_mae += weight * alloc.scene_mae_beans
        rm_scene_fb += weight * alloc.scene_fallback_prob
    rm_mean_sle = float(rm_scene_sle.mean())
    random_mix = BaselineReplayStats(
        name="random_mix",
        calls_per_scene=5,
        mean_sle=rm_mean_sle,
        rmse_log10=float(np.sqrt(rm_mean_sle)),
        mean_mae_beans=float(rm_scene_mae.mean()),
        fallback_rate=float(rm_scene_fb.mean()),
        scene_sle=rm_scene_sle,
        scene_mae_beans=rm_scene_mae,
        scene_fallback_prob=rm_scene_fb,
        selected_temperature=None,
    )

    oracle_stats, oracle_probs, modal_g_idx = _score_oracle_and_dev_selected(dataset)
    dev_sel_alloc = next(alloc for alloc in allocations if alloc.multiset[modal_g_idx] == swarm_size)
    dev_selected = BaselineReplayStats(
        name="dev_selected",
        calls_per_scene=5,
        mean_sle=dev_sel_alloc.mean_sle,
        rmse_log10=dev_sel_alloc.rmse_log10,
        mean_mae_beans=dev_sel_alloc.mean_mae_beans,
        fallback_rate=dev_sel_alloc.fallback_rate,
        scene_sle=dev_sel_alloc.scene_sle,
        scene_mae_beans=dev_sel_alloc.scene_mae_beans,
        scene_fallback_prob=dev_sel_alloc.scene_fallback_prob,
        selected_temperature=float(dataset.grid[modal_g_idx]),
    )

    baselines = {
        "1_greedy": single_greedy,
        "5_greedy": five_greedy,
        "random_mix": random_mix,
        "oracle_closest_guess": oracle_stats,
        "dev_selected": dev_selected,
    }

    cv_folds, cv_multi_sle, cv_shared_sle = _run_pilot_cv(
        allocations,
        n_scenes,
        n_folds=n_folds,
        cv_seed=cv_seed,
    )

    return PilotReplaySummary(
        grid=dataset.grid,
        num_scenes=n_scenes,
        draws_per_temp=draws_per_temp,
        fallback_count=dataset.fallback_count,
        allocations=tuple(allocations),
        best_multiset=best_multiset,
        best_shared=best_shared,
        baselines=baselines,
        oracle_selection_probs=oracle_probs,
        cv_folds=cv_folds,
        cv_multiset_sle=cv_multi_sle,
        cv_shared_sle=cv_shared_sle,
        optimism_multiset=cv_multi_sle - best_multiset.mean_sle,
        optimism_shared=cv_shared_sle - best_shared.mean_sle,
    )
