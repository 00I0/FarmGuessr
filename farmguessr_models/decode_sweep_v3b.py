"""Decode-only sweep harness for v3b checkpoints.

This module evaluates decode policy variants on a fixed held-out fold without
any retraining. Neural inference is executed once, then decoding is swept in
memory across many settings.
"""

from __future__ import annotations

import argparse
import gc
import concurrent.futures
import itertools
import json
import math
import os
import time
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from farmguessr_models import cnn_autoencode_backbone_spatial_v3b as v3b

LOGGER = v3b.LOGGER
CONFIG_FIELD_NAMES = {f.name for f in fields(v3b.LocationBackboneConfig)}

PATH_KEYS = {
    "training_table",
    "output_dir",
    "fold_assignment_path",
    "pretrained_checkpoint",
    "resume_from",
}
TUPLE_KEYS = {
    "top_n",
    "decoder_stage_channels",
    "selected_fold_ids",
    "validation_match_radii_m",
}


def _to_config_value_dict(raw: dict[str, Any]) -> dict[str, Any]:
    values = dict(raw)
    for key in PATH_KEYS:
        if key in values and values[key] not in (None, ""):
            values[key] = Path(values[key]).expanduser()
    for key in TUPLE_KEYS:
        if key in values and values[key] is not None:
            values[key] = tuple(values[key])
    return values


def load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    checkpoint = v3b.load_trusted_checkpoint(path, map_location=device)
    if "model_state_dict" not in checkpoint:
        raise RuntimeError(f"Checkpoint missing model_state_dict: {path}")
    return checkpoint


def build_base_config(checkpoint: dict[str, Any], args: argparse.Namespace) -> v3b.LocationBackboneConfig:
    if "config" in checkpoint and checkpoint["config"] is not None:
        config_values = _to_config_value_dict(dict(checkpoint["config"]))
        config = v3b.LocationBackboneConfig(**config_values)
    else:
        config = v3b.LocationBackboneConfig()

    if args.training_table is not None:
        config.training_table = args.training_table
    if args.fold_assignment_path is not None:
        config.fold_assignment_path = args.fold_assignment_path
    if args.output_dir is not None:
        config.output_dir = args.output_dir
    if args.experiment_name is not None:
        config.experiment_name = args.experiment_name
    config.rotating_holdout_enabled = False
    config.selected_fold_ids = (int(args.selected_fold_id),)
    config.num_folds_to_run = 1
    config.save_validation_artifacts = False
    config.save_validation_predictions = False
    return config


def build_profile_grid(profile: str) -> dict[str, list[Any]]:
    profile_name = profile.strip().lower()
    if profile_name == "quick":
        return {
            # Baseline heatmap-first sweep minimum requested by user.
            "candidate_prob_threshold": [0.06, 0.08, 0.10, 0.12],
            "candidate_pool_threshold": [0.03, 0.05],
            "candidate_pool_smoothing_sigma_cells": [1.0],
            "candidate_peak_window_size": [5],
            "candidate_final_min_distance_cells": [2.5, 3.0, 3.5, 4.0],
            "candidate_local_support_window_cells": [7],
            "decode_local_support_rescore": [True],
            # Keep quick profile decode-only and focused on raw threshold + NMS.
            "decode_modes_stage_b": [],
            "decode_calibration_enabled": [False],
            "decode_count_adjust_enabled": [False],
            "decode_count_adjust_slack": [0],
            "decoding_tile_size_cells": [40],
        }
    if profile_name == "exhaustive":
        return {
            "candidate_prob_threshold": [0.04, 0.06, 0.08, 0.10, 0.12],
            "candidate_pool_threshold": [0.02, 0.03, 0.05, 0.07],
            "candidate_pool_smoothing_sigma_cells": [0.6, 0.8, 1.0, 1.2, 1.5],
            "candidate_peak_window_size": [3, 5, 7],
            "candidate_final_min_distance_cells": [2.0, 2.5, 3.0, 3.5, 4.0],
            "candidate_local_support_window_cells": [5, 7, 9],
            "decode_local_support_rescore": [False, True],
            "decode_modes_stage_b": [
                "threshold_then_top_k",
                "threshold_then_count_adjust",
                "local_maxima_then_count_adjust",
            ],
            "decode_calibration_enabled": [False, True],
            "decode_count_adjust_enabled": [False, True],
            "decode_count_adjust_slack": [-4, -2, 0, 2, 4],
            "decoding_tile_size_cells": [24, 32, 40, 48, 64],
        }

    if profile_name == "refine1k":
        return {
            # 960 stage-A combinations:
            # 5 prob thresholds
            # * 2 pool thresholds
            # * 4 smoothing sigmas
            # * 2 peak windows
            # * 3 min-distance settings
            # * 2 local-support windows
            # * 2 rescore settings
            # = 960
            "candidate_prob_threshold": [0.045, 0.050, 0.055, 0.060, 0.065],
            "candidate_pool_threshold": [0.02, 0.03],
            "candidate_pool_smoothing_sigma_cells": [0.6, 0.8, 1.0, 1.2],
            "candidate_peak_window_size": [3, 5],
            "candidate_final_min_distance_cells": [2.0, 2.5, 3.0],
            "candidate_local_support_window_cells": [5, 7],
            "decode_local_support_rescore": [False, True],

            # keep stage B off for this profile
            "decode_modes_stage_b": [],
            "decode_calibration_enabled": [False],
            "decode_count_adjust_enabled": [False],
            "decode_count_adjust_slack": [0],
            "decoding_tile_size_cells": [40],
        }

    # standard
    return {
        "candidate_prob_threshold": [0.06, 0.08, 0.10, 0.12],
        "candidate_pool_threshold": [0.03, 0.05, 0.07],
        "candidate_pool_smoothing_sigma_cells": [0.8, 1.0, 1.2],
        "candidate_peak_window_size": [5],
        "candidate_final_min_distance_cells": [2.5, 3.0, 3.5, 4.0],
        "candidate_local_support_window_cells": [7],
        "decode_local_support_rescore": [True],
        "decode_modes_stage_b": [
            "threshold_then_top_k",
            "threshold_then_count_adjust",
            "local_maxima_then_count_adjust",
        ],
        "decode_calibration_enabled": [False, True],
        "decode_count_adjust_enabled": [False, True],
        "decode_count_adjust_slack": [-2, 0, 2],
        "decoding_tile_size_cells": [32, 40, 48],
    }


def _override_or(values: list[Any], override: Any) -> list[Any]:
    return [override] if override is not None else values


def generate_decode_sweep(args: argparse.Namespace) -> list[dict[str, Any]]:
    grid = build_profile_grid(args.grid_search_profile)
    stage_a_modes = ["raw_threshold_nms"]
    stage_b_modes = list(grid["decode_modes_stage_b"]) if args.enable_stage_b else []
    if args.decode_mode is not None:
        mode = str(args.decode_mode)
        if mode in stage_a_modes:
            stage_a_modes = [mode]
            stage_b_modes = []
        elif mode in stage_b_modes:
            stage_a_modes = []
            stage_b_modes = [mode]
        else:
            stage_a_modes = [mode]
            stage_b_modes = []

    stage_a_lists = {
        "decode_mode": stage_a_modes,
        "candidate_prob_threshold": _override_or(grid["candidate_prob_threshold"], args.candidate_prob_threshold),
        "candidate_pool_threshold": _override_or(grid["candidate_pool_threshold"], args.candidate_pool_threshold),
        "candidate_pool_smoothing_sigma_cells": _override_or(
            grid["candidate_pool_smoothing_sigma_cells"],
            args.candidate_pool_smoothing_sigma_cells,
        ),
        "candidate_peak_window_size": _override_or(grid["candidate_peak_window_size"], args.candidate_peak_window_size),
        "candidate_final_min_distance_cells": _override_or(
            grid["candidate_final_min_distance_cells"],
            args.candidate_final_min_distance_cells,
        ),
        "candidate_local_support_window_cells": _override_or(
            grid["candidate_local_support_window_cells"],
            args.candidate_local_support_window_cells,
        ),
        "decode_local_support_rescore": _override_or(
            grid["decode_local_support_rescore"],
            args.decode_local_support_rescore,
        ),
        "decode_calibration_enabled": _override_or([False], args.decode_calibration_enabled),
        "decode_count_adjust_enabled": _override_or([False], args.decode_count_adjust_enabled),
        "decode_count_adjust_slack": _override_or([0], args.decode_count_adjust_slack),
        "decoding_tile_size_cells": _override_or([40], args.decoding_tile_size_cells),
    }
    stage_b_lists = {
        "decode_mode": stage_b_modes,
        # Keep Stage B focused on count-aware behavior by default. This avoids
        # an exponential blow-up from crossing all Stage A heatmap parameters.
        "candidate_prob_threshold": _override_or([0.08], args.candidate_prob_threshold),
        "candidate_pool_threshold": _override_or([0.05], args.candidate_pool_threshold),
        "candidate_pool_smoothing_sigma_cells": _override_or([1.0], args.candidate_pool_smoothing_sigma_cells),
        "candidate_peak_window_size": _override_or([5], args.candidate_peak_window_size),
        "candidate_final_min_distance_cells": _override_or([3.0], args.candidate_final_min_distance_cells),
        "candidate_local_support_window_cells": _override_or([7], args.candidate_local_support_window_cells),
        "decode_local_support_rescore": _override_or([True], args.decode_local_support_rescore),
        "decode_calibration_enabled": _override_or(
            grid["decode_calibration_enabled"],
            args.decode_calibration_enabled,
        ),
        "decode_count_adjust_enabled": _override_or(
            grid["decode_count_adjust_enabled"],
            args.decode_count_adjust_enabled,
        ),
        "decode_count_adjust_slack": _override_or(
            grid["decode_count_adjust_slack"],
            args.decode_count_adjust_slack,
        ),
        "decoding_tile_size_cells": _override_or(
            grid["decoding_tile_size_cells"],
            args.decoding_tile_size_cells,
        ),
    }

    combos: list[dict[str, Any]] = []
    for stage_name, lists in (("stage_a", stage_a_lists), ("stage_b", stage_b_lists)):
        if not lists["decode_mode"]:
            continue
        keys = list(lists.keys())
        value_lists = [lists[k] for k in keys]
        for values in itertools.product(*value_lists):
            row = {k: v for k, v in zip(keys, values, strict=True)}
            row["sweep_stage"] = stage_name
            combos.append(row)

    deduped: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for row in combos:
        fingerprint = tuple(row[k] for k in sorted(row.keys()))
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        deduped.append(row)
    if int(args.max_combinations) > 0:
        deduped = deduped[: int(args.max_combinations)]
    return deduped


def config_with_decode_overrides(base: v3b.LocationBackboneConfig, overrides: dict[str, Any]) -> v3b.LocationBackboneConfig:
    values = asdict(base)
    for key, value in overrides.items():
        if key in CONFIG_FIELD_NAMES:
            values[key] = value
    return v3b.LocationBackboneConfig(**values)


def composite_score_from_metrics(metrics: dict[str, Any]) -> float:
    wf1_1000 = float(metrics.get("weighted_f1_1000m", math.nan))
    wf1_2000 = float(metrics.get("weighted_f1_2000m", math.nan))
    dist_med = float(metrics.get("site_nearest_dist_median", math.nan))
    decoded_count = float(metrics.get("decoded_candidate_count", 0.0))
    true_count = float(metrics.get("actual_positive_cell_count", 0.0))
    count_cal_score = math.exp(-abs(math.log((decoded_count + 1e-6) / (true_count + 1e-6))))
    return (
        0.45 * (0.0 if math.isnan(wf1_1000) else wf1_1000)
        + 0.25 * (0.0 if math.isnan(wf1_2000) else wf1_2000)
        + 0.20 * math.exp(-(2000.0 if math.isnan(dist_med) else dist_med) / 2000.0)
        + 0.10 * count_cal_score
    )


def get_stitched_cache_path(output_dir: Path, fold_id: int) -> Path:
    return output_dir / f"stitched_fold_{int(fold_id)}.npz"


def save_stitched_cache(path: Path, outputs: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        dense_prob=outputs["dense_prob"],
        dense_offsets=outputs["dense_offsets"],
        patch_preds=outputs["patch_preds"],
        patch_trues=outputs["patch_trues"],
        validation_logits=outputs["validation_logits"],
        validation_prob=outputs["validation_prob"],
        predicted_count_prior=np.asarray([outputs["predicted_count_prior"]], dtype=np.float64),
    )


def load_stitched_cache(path: Path) -> dict[str, Any]:
    data = np.load(path)
    return {
        "dense_prob": np.asarray(data["dense_prob"], dtype=np.float32),
        "dense_offsets": np.asarray(data["dense_offsets"], dtype=np.float32),
        "patch_preds": np.asarray(data["patch_preds"], dtype=np.float32),
        "patch_trues": np.asarray(data["patch_trues"], dtype=np.float32),
        "validation_logits": np.asarray(data["validation_logits"], dtype=np.float32),
        "validation_prob": np.asarray(data["validation_prob"], dtype=np.float32),
        "predicted_count_prior": float(np.asarray(data["predicted_count_prior"]).reshape(-1)[0]),
    }


def resolve_decode_workers(raw_workers: int) -> int:
    if int(raw_workers) > 0:
        return int(raw_workers)
    cpu = max(1, int(os.cpu_count() or 1))
    return max(1, min(8, cpu - 1))


def run_decode_sweep(args: argparse.Namespace) -> dict[str, Any]:
    start = time.time()
    device = v3b.select_torch_device()
    checkpoint = load_checkpoint(args.checkpoint, device)
    base_config = build_base_config(checkpoint, args)
    output_dir = base_config.output_dir / base_config.experiment_name if base_config.experiment_name else base_config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Decode-only sweep checkpoint=%s fold=%s profile=%s", args.checkpoint, args.selected_fold_id, args.grid_search_profile)

    df = v3b.load_training_table(base_config.training_table)
    if "feature_columns" in checkpoint and checkpoint["feature_columns"] is not None:
        feature_columns = tuple(str(c) for c in checkpoint["feature_columns"])
        missing = [c for c in feature_columns if c not in df.columns]
        if missing:
            raise RuntimeError(f"Checkpoint feature columns missing from table: {missing[:10]}")
    else:
        feature_columns = v3b.select_feature_columns(df, config=base_config, checkpoint=checkpoint)
    benchmark_config = v3b.make_benchmark_config(base_config)
    folds = v3b.get_or_create_fold_assignments(df, benchmark_config)

    if int(args.selected_fold_id) < 0 or int(args.selected_fold_id) >= int(base_config.n_folds):
        raise ValueError(f"selected-fold-id {args.selected_fold_id} is out of range for n_folds={base_config.n_folds}")

    prepared = v3b.prepare_fold_data(
        df=df,
        folds=folds,
        feature_columns=feature_columns,
        checkpoint=checkpoint,
        config=base_config,
        fold_id=int(args.selected_fold_id),
    )
    if not bool(prepared.valid_mask.any()):
        raise RuntimeError(f"Held-out valid mask is empty for fold {args.selected_fold_id}")
    LOGGER.info(
        "Prepared held-out fold=%s train_rows=%s val_rows=%s valid_cells=%s",
        args.selected_fold_id,
        len(prepared.train),
        len(prepared.validation),
        int(prepared.valid_mask.sum()),
    )

    cache_path = get_stitched_cache_path(output_dir, int(args.selected_fold_id))
    if args.reuse_stitched_cache and cache_path.exists():
        LOGGER.info("Reusing stitched cache: %s", cache_path)
        stitched_outputs = load_stitched_cache(cache_path)
    else:
        model_kwargs = v3b.model_kwargs_from_config(base_config, feature_channels=len(feature_columns), checkpoint=checkpoint)
        model = v3b.AutoencoderBackboneLocationModelV3(**model_kwargs).to(device)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.eval()
        LOGGER.info("Running stitched inference once on held-out fold %s", args.selected_fold_id)
        stitched_outputs = v3b.predict_validation_stitched_v3(
            model=model,
            all_features=prepared.all_features,
            all_rows=np.concatenate([prepared.train_rows, prepared.validation_rows]).astype(np.int32, copy=False),
            all_cols=np.concatenate([prepared.train_cols, prepared.validation_cols]).astype(np.int32, copy=False),
            validation_rows=prepared.validation_rows,
            validation_cols=prepared.validation_cols,
            topology=prepared.topology,
            config=base_config,
            center_weight=prepared.center_weight,
            val_positive_sites=prepared.validation_positive_sites,
            valid_mask=prepared.valid_mask,
            device=device,
        )
        if args.cache_stitched_arrays:
            LOGGER.info("Saving stitched cache: %s", cache_path)
            save_stitched_cache(cache_path, stitched_outputs)
        del model

    # Keep only minimal arrays after one-time inference and free model memory.
    validation_df = prepared.validation
    validation_positive_sites = prepared.validation_positive_sites
    valid_mask = prepared.valid_mask
    topology = prepared.topology
    del checkpoint
    del df
    del folds
    del prepared
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    location_metrics = v3b.evaluate_location_predictions(
        validation_df,
        location_probability=stitched_outputs["validation_prob"],
        config=base_config,
    )

    combinations = generate_decode_sweep(args)
    if not combinations:
        raise RuntimeError("No decode combinations generated")
    LOGGER.info("Decode combinations to test: %s", len(combinations))
    workers = resolve_decode_workers(int(args.decode_workers))
    LOGGER.info("Decode workers: %s", workers)

    def evaluate_single_combo(idx: int, combo: dict[str, Any]) -> dict[str, Any]:
        decode_config = config_with_decode_overrides(base_config, combo)
        decode_tiles = v3b.build_decoding_tiles_for_shape(
            (int(topology.n_rows), int(topology.n_cols)),
            int(decode_config.decoding_tile_size_cells),
            valid_mask,
        )
        candidates, decode_debug = v3b.decode_candidates_v3b(
            dense_prob=stitched_outputs["dense_prob"],
            dense_offsets=stitched_outputs["dense_offsets"],
            valid_mask=valid_mask,
            predicted_count_prior=float(stitched_outputs["predicted_count_prior"]),
            config=decode_config,
            decode_tiles=decode_tiles,
            rng=np.random.default_rng(base_config.random_seed + int(args.selected_fold_id) * 1009 + idx),
        )
        site_metrics = v3b.evaluate_site_metrics(
            candidates,
            validation_positive_sites,
            decode_config,
            stitched_outputs["patch_preds"],
            stitched_outputs["patch_trues"],
            predicted_count_prior=float(stitched_outputs["predicted_count_prior"]),
        )
        merged: dict[str, Any] = {
            "setting_id": idx,
            "selected_fold_id": int(args.selected_fold_id),
            **combo,
            **location_metrics,
            **decode_debug,
            **site_metrics,
        }
        if "count_target_budget" in merged and "count_budget" not in merged:
            merged["count_budget"] = merged["count_target_budget"]
        merged["sweep_count_calibration_score"] = math.exp(
            -abs(
                math.log(
                    (float(merged.get("decoded_candidate_count", 0.0)) + 1e-6)
                    / (float(merged.get("actual_positive_cell_count", 0.0)) + 1e-6)
                )
            )
        )
        merged["sweep_composite_score"] = composite_score_from_metrics(merged)
        return merged

    results: list[dict[str, Any]] = []
    if workers <= 1:
        for idx, combo in enumerate(combinations, start=1):
            merged = evaluate_single_combo(idx, combo)
            results.append(merged)
            if idx == 1 or idx % 25 == 0 or idx == len(combinations):
                LOGGER.info(
                    "Sweep progress %s/%s mode=%s wf1@1000=%.4f wf1@2000=%.4f dist_med=%.1f decoded=%s",
                    idx,
                    len(combinations),
                    combo.get("decode_mode"),
                    float(merged.get("weighted_f1_1000m", math.nan)),
                    float(merged.get("weighted_f1_2000m", math.nan)),
                    float(merged.get("site_nearest_dist_median", math.nan)),
                    int(float(merged.get("decoded_candidate_count", 0.0))),
                )
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            future_map = {
                executor.submit(evaluate_single_combo, idx, combo): (idx, combo)
                for idx, combo in enumerate(combinations, start=1)
            }
            completed = 0
            staged_results: dict[int, dict[str, Any]] = {}
            for future in concurrent.futures.as_completed(future_map):
                idx, combo = future_map[future]
                merged = future.result()
                staged_results[idx] = merged
                completed += 1
                if completed == 1 or completed % 25 == 0 or completed == len(combinations):
                    LOGGER.info(
                        "Sweep progress %s/%s mode=%s wf1@1000=%.4f wf1@2000=%.4f dist_med=%.1f decoded=%s",
                        completed,
                        len(combinations),
                        combo.get("decode_mode"),
                        float(merged.get("weighted_f1_1000m", math.nan)),
                        float(merged.get("weighted_f1_2000m", math.nan)),
                        float(merged.get("site_nearest_dist_median", math.nan)),
                        int(float(merged.get("decoded_candidate_count", 0.0))),
                    )
            results = [staged_results[i] for i in sorted(staged_results)]

    results_df = pd.DataFrame(results)
    if results_df.empty:
        raise RuntimeError("Sweep produced no results")

    csv_path = output_dir / "decode_sweep_results.csv"
    json_path = output_dir / "decode_sweep_results.json"
    results_df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(v3b.to_jsonable(results), indent=2, sort_keys=True), encoding="utf-8")

    best_1000 = results_df.sort_values(["weighted_f1_1000m", "sweep_composite_score"], ascending=[False, False]).head(1)
    best_2000 = results_df.sort_values(["weighted_f1_2000m", "sweep_composite_score"], ascending=[False, False]).head(1)
    best_dist = results_df.sort_values(["site_nearest_dist_median", "sweep_composite_score"], ascending=[True, False]).head(1)
    best_comp = results_df.sort_values(["sweep_composite_score", "weighted_f1_1000m"], ascending=[False, False]).head(1)
    best_1000.to_csv(output_dir / "best_by_weighted_f1_1000.csv", index=False)
    best_2000.to_csv(output_dir / "best_by_weighted_f1_2000.csv", index=False)
    best_dist.to_csv(output_dir / "best_by_median_distance.csv", index=False)
    best_comp.to_csv(output_dir / "best_by_composite_score.csv", index=False)

    if args.save_best_artifacts:
        top_k = max(1, int(args.top_k_plots))
        top_rows = results_df.sort_values(["sweep_composite_score"], ascending=[False]).head(top_k)
        artifacts_root = output_dir / "best_decode_artifacts"
        artifacts_root.mkdir(parents=True, exist_ok=True)
        for rank, (_, row) in enumerate(top_rows.iterrows(), start=1):
            setting_id = int(row["setting_id"])
            combo = combinations[setting_id - 1]
            decode_config = config_with_decode_overrides(base_config, combo)
            decode_tiles = v3b.build_decoding_tiles_for_shape(
                (int(topology.n_rows), int(topology.n_cols)),
                int(decode_config.decoding_tile_size_cells),
                valid_mask,
            )
            candidates, _ = v3b.decode_candidates_v3b(
                dense_prob=stitched_outputs["dense_prob"],
                dense_offsets=stitched_outputs["dense_offsets"],
                valid_mask=valid_mask,
                predicted_count_prior=float(stitched_outputs["predicted_count_prior"]),
                config=decode_config,
                decode_tiles=decode_tiles,
                rng=np.random.default_rng(base_config.random_seed + int(args.selected_fold_id) * 1009 + setting_id),
            )
            run_dir = artifacts_root / f"rank_{rank:02d}_setting_{setting_id:04d}"
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "decode_setting.json").write_text(
                json.dumps(v3b.to_jsonable({"setting_id": setting_id, **combo}), indent=2, sort_keys=True),
                encoding="utf-8",
            )
            v3b.save_validation_artifacts(
                run_dir,
                dense_prob=stitched_outputs["dense_prob"],
                valid_mask=valid_mask,
                candidates=candidates,
                positives=validation_positive_sites,
                grid_resolution_m=base_config.grid_resolution_m,
                match_radius_m=2000.0,
                top_n=500,
            )

    summary = {
        "checkpoint": str(args.checkpoint),
        "selected_fold_id": int(args.selected_fold_id),
        "grid_search_profile": str(args.grid_search_profile),
        "num_combinations": int(len(combinations)),
        "results_csv": str(csv_path),
        "results_json": str(json_path),
        "best_by_composite_score_csv": str(output_dir / "best_by_composite_score.csv"),
        "elapsed_s": float(time.time() - start),
    }
    (output_dir / "decode_sweep_summary.json").write_text(
        json.dumps(v3b.to_jsonable(summary), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=v3b.DEFAULT_OUTPUT_DIR / "dev" / "fold_0" / "best_by_validation_score.pt",
    )
    parser.add_argument("--training-table", type=Path, default=v3b.DEFAULT_TRAINING_TABLE)
    parser.add_argument("--fold-assignment-path", type=Path, default=None)
    parser.add_argument("--selected-fold-id", type=int, default=0)
    parser.add_argument("--experiment-name", default="decode_sweep_v3b")
    parser.add_argument("--output-dir", type=Path, default=v3b.DEFAULT_OUTPUT_DIR / "decode_sweeps")

    parser.add_argument(
        "--decode-mode",
        choices=(
            "raw_threshold_nms",
            "top_k_from_count",
            "threshold_then_top_k",
            "threshold_then_count_adjust",
            "local_maxima_then_count_adjust",
        ),
        default=None,
    )
    parser.add_argument("--candidate-prob-threshold", type=float, default=None)
    parser.add_argument("--candidate-pool-threshold", type=float, default=None)
    parser.add_argument("--candidate-pool-smoothing-sigma-cells", type=float, default=None)
    parser.add_argument("--candidate-peak-window-size", type=int, default=None)
    parser.add_argument("--candidate-final-min-distance-cells", type=float, default=None)
    parser.add_argument("--candidate-local-support-window-cells", type=int, default=None)
    parser.add_argument("--decode-local-support-rescore", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--decode-calibration-enabled", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--decode-count-adjust-enabled", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--decode-count-adjust-slack", type=int, default=None)
    parser.add_argument("--decoding-tile-size-cells", type=int, default=None)
    parser.add_argument("--top-k-plots", type=int, default=5)
    parser.add_argument("--save-best-artifacts", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--decode-workers", type=int, default=12, help="0=auto")
    parser.add_argument("--enable-stage-b", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--max-combinations", type=int, default=0, help="0=all generated")
    parser.add_argument(
        "--grid-search-profile",
        choices=("quick", "standard", "exhaustive", "refine1k"),
        default="quick",
    )
    parser.add_argument("--cache-stitched-arrays", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--reuse-stitched-cache", action=argparse.BooleanOptionalAction, default=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    v3b.configure_logging()
    parser = build_parser()
    args = parser.parse_args(argv)
    result = run_decode_sweep(args)
    print(json.dumps(v3b.to_jsonable(result), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
