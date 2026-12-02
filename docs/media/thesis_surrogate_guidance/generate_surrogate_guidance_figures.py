#!/usr/bin/env python3
"""Generate thesis figures comparing clean and noisy surrogate guidance."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from polydiff.data.diagnostics import compare_polygon_metric_tables, polygon_metric_table, summarize_polygon_dataset
from polydiff.data.polygon_dataset import load_polygon_dataset
from polydiff.pocket_conditioning.data import load_eval_pockets
from polydiff.pocket_conditioning.geometry import pocket_fit_state_numpy
from polydiff.pocket_conditioning.study import (
    SurrogatePocketFitGuidance,
    _load_reward_config,
    _predict_surrogate_scores,
    _sample_with_seed,
    _wrap_guidance_schedule,
)
from polydiff.pocket_conditioning.surrogate import load_pocket_surrogate_checkpoint
from polydiff.sampling.runtime import load_diffusion_from_checkpoint


OUTPUT_DIR = Path(__file__).resolve().parent
CASE_SUMMARY_CSV = OUTPUT_DIR / "surrogate_guidance_case_summary.csv"
POCKET_SUMMARY_CSV = OUTPUT_DIR / "surrogate_guidance_pocket_summary.csv"
SAMPLE_METRICS_CSV = OUTPUT_DIR / "surrogate_guidance_sample_metrics.csv"
METADATA_JSON = OUTPUT_DIR / "surrogate_guidance_metadata.json"

ERROR_BAR_PDF = OUTPUT_DIR / "surrogate_guidance_error_bar.pdf"
ERROR_BAR_PNG = OUTPUT_DIR / "surrogate_guidance_error_bar.png"
TRADEOFF_PDF = OUTPUT_DIR / "surrogate_guidance_shift_tradeoff.pdf"
TRADEOFF_PNG = OUTPUT_DIR / "surrogate_guidance_shift_tradeoff.png"

CASE_ORDER = [
    "unguided",
    "surrogate-clean",
    "surrogate-noisy",
    "surrogate-noisy+t",
]

CASE_STYLES: dict[str, dict[str, str]] = {
    "unguided": {
        "label": "Unguided",
        "short_label": "Unguided",
        "scatter_label": "Unguided",
        "color": "#6B7280",
    },
    "surrogate-clean": {
        "label": "Clean-Trained Surrogate",
        "short_label": "Clean",
        "scatter_label": "Clean surrogate",
        "color": "#D97706",
    },
    "surrogate-noisy": {
        "label": "Noisy-Trained Surrogate",
        "short_label": "Noisy",
        "scatter_label": "Noisy surrogate",
        "color": "#2563EB",
    },
    "surrogate-noisy+t": {
        "label": "Noisy-Trained Surrogate + t",
        "short_label": "Noisy + t",
        "scatter_label": "Noisy surrogate + t",
        "color": "#059669",
    },
}


def _checkpoint_metadata(path: Path) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu")
    config = checkpoint.get("config", {})
    return {
        "path": str(path),
        "best_epoch": checkpoint.get("best_epoch"),
        "best_val_mae": checkpoint.get("best_val_mae"),
        "noise_enabled": (config.get("noise") or {}).get("enabled"),
        "timestep_conditioning": config.get("timestep_conditioning"),
    }


def _evaluation_config() -> dict[str, Any]:
    return {
        "prior_checkpoint_path": str(REPO_ROOT / "models/run_0021__pocket-fit-prior-mlp-hexagons/diffusion_final.pt"),
        "clean_surrogate_checkpoint_path": str(
            REPO_ROOT
            / "models/pocket_conditioning/run_0003__thesis-clean-pilot-no-t-pocket-surrogate-no-t-pairs-train/pocket_surrogate_best.pt"
        ),
        "noisy_surrogate_checkpoint_path": str(
            REPO_ROOT
            / "models/pocket_conditioning/run_0002__pocket-fit-conditioning-no-t-pocket-surrogate-no-t-pairs-train/pocket_surrogate_best.pt"
        ),
        "noisy_t_surrogate_checkpoint_path": str(
            REPO_ROOT
            / "models/pocket_conditioning/run_0001__pocket-fit-conditioning-with-t-pocket-surrogate-with-t-pairs-train/pocket_surrogate_best.pt"
        ),
        "eval_pockets_path": str(REPO_ROOT / "data/pocket_conditioning/pocket-fit-conditioning/eval_pockets.npz"),
        "reference_data_path": str(REPO_ROOT / "data/raw/hexagons.npz"),
        "num_eval_pockets": 8,
        "num_samples_per_pocket": 64,
        "n_steps": 50,
        "guidance_schedule": "all",
        "guidance_scale": 8.0,
        "base_seed": 4400,
        "note": (
            "All-step guidance is used here because it stresses the noisy-state mismatch directly. "
            "That regime cleanly separates clean-trained and noisy-trained surrogate guidance in this pilot evaluation."
        ),
    }


def _reward_config() -> dict[str, Any]:
    return {
        "target_area_ratio": 0.22,
        "target_clearance": 0.10,
        "inside_temperature": 0.06,
        "outside_weight": 3.5,
        "area_weight": 8.0,
        "clearance_weight": 4.0,
        "sample_fractions": [0.0, 0.25, 0.5, 0.75],
        "success_threshold": 0.55,
    }


def _evaluate_case(
    *,
    diffusion,
    case_id: str,
    guidance_builder,
    eval_pockets: np.ndarray,
    reward,
    reference_table: pd.DataFrame,
    num_samples_per_pocket: int,
    n_vertices: int,
    n_steps: int,
    seed: int,
    surrogate_eval_model,
    surrogate_eval_uses_t: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    sample_rows: list[dict[str, Any]] = []
    pocket_rows: list[dict[str, Any]] = []
    all_samples: list[np.ndarray] = []

    for pocket_index, pocket_coords in enumerate(eval_pockets):
        pocket_tensor = torch.from_numpy(pocket_coords).to(diffusion.device, dtype=torch.float32)
        guidance = guidance_builder(pocket_tensor)
        raw = _sample_with_seed(
            diffusion,
            shape=(num_samples_per_pocket, n_vertices * 2),
            n_steps=n_steps,
            guidance=guidance,
            seed=seed + pocket_index,
        )
        samples = raw.reshape(num_samples_per_pocket, n_vertices, 2).astype(np.float32, copy=False)
        fit_state = pocket_fit_state_numpy(samples, pocket_coords, reward)
        regularity_table = polygon_metric_table(samples)

        if surrogate_eval_model is not None:
            surrogate_pred = _predict_surrogate_scores(
                surrogate_eval_model,
                samples=samples,
                pocket_coords=pocket_coords,
                device=diffusion.device,
                uses_t=surrogate_eval_uses_t,
            )
        else:
            surrogate_pred = None

        sample_fit = np.asarray(fit_state.fit_score, dtype=np.float64)
        pocket_rows.append(
            {
                "case_id": case_id,
                "case_label": CASE_STYLES[case_id]["label"],
                "pocket_index": pocket_index,
                "fit_score_mean": float(sample_fit.mean()),
                "fit_score_std": float(sample_fit.std()),
                "deviation_from_perfect_fit": float(1.0 - sample_fit.mean()),
                "self_intersection_rate": float(np.asarray(fit_state.self_intersection, dtype=np.float64).mean()),
            }
        )

        for sample_index in range(num_samples_per_pocket):
            row = {
                "case_id": case_id,
                "case_label": CASE_STYLES[case_id]["label"],
                "pocket_index": pocket_index,
                "sample_index": sample_index,
                "fit_score": float(fit_state.fit_score[sample_index]),
                "inside_fraction": float(fit_state.inside_fraction[sample_index]),
                "outside_penalty": float(fit_state.outside_penalty[sample_index]),
                "area_ratio": float(fit_state.area_ratio[sample_index]),
                "clearance_mean": float(fit_state.clearance_mean[sample_index]),
                "self_intersection": float(regularity_table.iloc[sample_index]["self_intersection"]),
                "regularity_score": float(regularity_table.iloc[sample_index]["score"]),
            }
            if surrogate_pred is not None:
                row["surrogate_pred"] = float(surrogate_pred[sample_index])
                row["surrogate_true_gap"] = float(surrogate_pred[sample_index] - fit_state.fit_score[sample_index])
            sample_rows.append(row)
        all_samples.append(samples)

    stacked_samples = np.concatenate(all_samples, axis=0)
    sample_frame = pd.DataFrame(sample_rows)
    pocket_frame = pd.DataFrame(pocket_rows)
    generated_table = polygon_metric_table(stacked_samples)
    generated_summary = summarize_polygon_dataset(stacked_samples)
    distribution_distances = compare_polygon_metric_tables(reference_table, generated_table)
    fit_score = sample_frame["fit_score"].to_numpy(dtype=float, copy=False)
    summary_row: dict[str, Any] = {
        "case_id": case_id,
        "case_label": CASE_STYLES[case_id]["label"],
        "fit_score_mean": float(fit_score.mean()),
        "fit_score_std": float(fit_score.std()),
        "fit_score_p95": float(np.quantile(fit_score, 0.95)),
        "fit_success_rate": float(np.mean(fit_score >= float(reward.success_threshold))),
        "inside_fraction_mean": float(sample_frame["inside_fraction"].mean()),
        "outside_penalty_mean": float(sample_frame["outside_penalty"].mean()),
        "area_ratio_mean": float(sample_frame["area_ratio"].mean()),
        "clearance_mean": float(sample_frame["clearance_mean"].mean()),
        "generated_summary.score_mean": float(generated_summary["score_mean"]),
        "generated_summary.self_intersection_rate": float(generated_summary["self_intersection_rate"]),
        "distribution_distances.shape_distribution_shift_mean_normalized_w1": float(
            distribution_distances["shape_distribution_shift_mean_normalized_w1"]
        ),
        "deviation_from_perfect_fit": float(1.0 - fit_score.mean()),
    }
    if "surrogate_true_gap" in sample_frame.columns:
        summary_row["surrogate_true_gap_mean"] = float(sample_frame["surrogate_true_gap"].mean())
        summary_row["surrogate_pred_mean"] = float(sample_frame["surrogate_pred"].mean())
    return sample_frame, pocket_frame, summary_row


def compute_outputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    eval_cfg = _evaluation_config()
    reward_cfg = _reward_config()
    reward = _load_reward_config(reward_cfg)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint, diffusion, _, max_vertices = load_diffusion_from_checkpoint(
        Path(eval_cfg["prior_checkpoint_path"]),
        device=device,
    )
    n_vertices = int(checkpoint.get("n_vertices", max_vertices))
    eval_pockets = load_eval_pockets(Path(eval_cfg["eval_pockets_path"]))[: int(eval_cfg["num_eval_pockets"])]
    reference_table = polygon_metric_table(load_polygon_dataset(Path(eval_cfg["reference_data_path"])))

    _, clean_model = load_pocket_surrogate_checkpoint(
        Path(eval_cfg["clean_surrogate_checkpoint_path"]),
        device=diffusion.device,
    )
    _, noisy_model = load_pocket_surrogate_checkpoint(
        Path(eval_cfg["noisy_surrogate_checkpoint_path"]),
        device=diffusion.device,
    )
    _, noisy_t_model = load_pocket_surrogate_checkpoint(
        Path(eval_cfg["noisy_t_surrogate_checkpoint_path"]),
        device=diffusion.device,
    )

    schedule_name = str(eval_cfg["guidance_schedule"])
    n_steps = int(eval_cfg["n_steps"])
    scale = float(eval_cfg["guidance_scale"])
    num_samples_per_pocket = int(eval_cfg["num_samples_per_pocket"])
    base_seed = int(eval_cfg["base_seed"])

    def clean_guidance_builder(pocket_tensor: torch.Tensor | None):
        if pocket_tensor is None:
            return None
        return _wrap_guidance_schedule(
            SurrogatePocketFitGuidance(
                model=clean_model,
                pocket_coords=pocket_tensor,
                n_vertices=n_vertices,
                scale=scale,
                timestep_conditioning=False,
            ),
            schedule_name=schedule_name,
            num_steps=n_steps,
        )

    def noisy_guidance_builder(pocket_tensor: torch.Tensor | None):
        if pocket_tensor is None:
            return None
        return _wrap_guidance_schedule(
            SurrogatePocketFitGuidance(
                model=noisy_model,
                pocket_coords=pocket_tensor,
                n_vertices=n_vertices,
                scale=scale,
                timestep_conditioning=False,
            ),
            schedule_name=schedule_name,
            num_steps=n_steps,
        )

    def noisy_t_guidance_builder(pocket_tensor: torch.Tensor | None):
        if pocket_tensor is None:
            return None
        return _wrap_guidance_schedule(
            SurrogatePocketFitGuidance(
                model=noisy_t_model,
                pocket_coords=pocket_tensor,
                n_vertices=n_vertices,
                scale=scale,
                timestep_conditioning=True,
            ),
            schedule_name=schedule_name,
            num_steps=n_steps,
        )

    case_specs = [
        ("unguided", None, None, False),
        ("surrogate-clean", clean_guidance_builder, clean_model, False),
        ("surrogate-noisy", noisy_guidance_builder, noisy_model, False),
        ("surrogate-noisy+t", noisy_t_guidance_builder, noisy_t_model, True),
    ]

    sample_frames: list[pd.DataFrame] = []
    pocket_frames: list[pd.DataFrame] = []
    case_rows: list[dict[str, Any]] = []

    for index, (case_id, builder, model, uses_t) in enumerate(case_specs, start=1):
        print(f"[thesis-figures] case {index}/{len(case_specs)}: {case_id}", flush=True)
        guidance_builder = (lambda _pocket_tensor: None) if builder is None else builder
        sample_frame, pocket_frame, summary_row = _evaluate_case(
            diffusion=diffusion,
            case_id=case_id,
            guidance_builder=guidance_builder,
            eval_pockets=eval_pockets,
            reward=reward,
            reference_table=reference_table,
            num_samples_per_pocket=num_samples_per_pocket,
            n_vertices=n_vertices,
            n_steps=n_steps,
            seed=base_seed + (1000 * index),
            surrogate_eval_model=model,
            surrogate_eval_uses_t=uses_t,
        )
        print(
            "[thesis-figures] "
            f"{case_id}: deviation={summary_row['deviation_from_perfect_fit']:.3f} "
            f"shift={summary_row['distribution_distances.shape_distribution_shift_mean_normalized_w1']:.3f}",
            flush=True,
        )
        sample_frames.append(sample_frame)
        pocket_frames.append(pocket_frame)
        case_rows.append(summary_row)

    sample_df = pd.concat(sample_frames, ignore_index=True)
    pocket_df = pd.concat(pocket_frames, ignore_index=True)
    case_df = pd.DataFrame(case_rows)
    case_df["case_order"] = case_df["case_id"].map({case_id: idx for idx, case_id in enumerate(CASE_ORDER)})
    case_df["color"] = case_df["case_id"].map(lambda value: CASE_STYLES[value]["color"])
    case_df["distributional_shift"] = case_df["distribution_distances.shape_distribution_shift_mean_normalized_w1"]
    case_df = case_df.sort_values("case_order").reset_index(drop=True)
    pocket_df["case_order"] = pocket_df["case_id"].map({case_id: idx for idx, case_id in enumerate(CASE_ORDER)})
    pocket_df["color"] = pocket_df["case_id"].map(lambda value: CASE_STYLES[value]["color"])
    pocket_df = pocket_df.sort_values(["case_order", "pocket_index"]).reset_index(drop=True)
    sample_df["case_order"] = sample_df["case_id"].map({case_id: idx for idx, case_id in enumerate(CASE_ORDER)})
    sample_df = sample_df.sort_values(["case_order", "pocket_index", "sample_index"]).reset_index(drop=True)

    metadata = {
        "evaluation": eval_cfg,
        "reward": reward_cfg,
        "device": str(device),
        "prior_checkpoint": _checkpoint_metadata(Path(eval_cfg["prior_checkpoint_path"])),
        "clean_surrogate_checkpoint": _checkpoint_metadata(Path(eval_cfg["clean_surrogate_checkpoint_path"])),
        "noisy_surrogate_checkpoint": _checkpoint_metadata(Path(eval_cfg["noisy_surrogate_checkpoint_path"])),
        "noisy_t_surrogate_checkpoint": _checkpoint_metadata(Path(eval_cfg["noisy_t_surrogate_checkpoint_path"])),
        "case_order": CASE_ORDER,
    }
    return sample_df, pocket_df, case_df, metadata


def save_outputs(
    *,
    sample_df: pd.DataFrame,
    pocket_df: pd.DataFrame,
    case_df: pd.DataFrame,
    metadata: dict[str, Any],
) -> None:
    sample_df.to_csv(SAMPLE_METRICS_CSV, index=False)
    pocket_df.to_csv(POCKET_SUMMARY_CSV, index=False)
    case_df.to_csv(CASE_SUMMARY_CSV, index=False)
    METADATA_JSON.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_saved_outputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    case_df = pd.read_csv(CASE_SUMMARY_CSV)
    pocket_df = pd.read_csv(POCKET_SUMMARY_CSV)
    case_df["case_order"] = case_df["case_id"].map({case_id: idx for idx, case_id in enumerate(CASE_ORDER)})
    if "distributional_shift" not in case_df.columns:
        case_df["distributional_shift"] = case_df["distribution_distances.shape_distribution_shift_mean_normalized_w1"]
    pocket_df["case_order"] = pocket_df["case_id"].map({case_id: idx for idx, case_id in enumerate(CASE_ORDER)})
    case_df = case_df.sort_values("case_order").reset_index(drop=True)
    pocket_df = pocket_df.sort_values(["case_order", "pocket_index"]).reset_index(drop=True)
    return case_df, pocket_df


def _style_axes(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.18, linewidth=0.8)


def plot_error_bars(case_df: pd.DataFrame, pocket_df: pd.DataFrame) -> None:
    del case_df
    grouped = (
        pocket_df.groupby(["case_id", "case_label", "case_order"], as_index=False)
        .agg(
            deviation_mean=("deviation_from_perfect_fit", "mean"),
            deviation_std=("deviation_from_perfect_fit", "std"),
        )
        .sort_values("case_order")
    )
    x = np.arange(grouped.shape[0], dtype=float)
    colors = [CASE_STYLES[case_id]["color"] for case_id in grouped["case_id"]]

    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    bars = ax.bar(
        x,
        grouped["deviation_mean"].to_numpy(dtype=float),
        yerr=grouped["deviation_std"].fillna(0.0).to_numpy(dtype=float),
        capsize=5,
        width=0.66,
        color=colors,
        edgecolor="black",
        linewidth=0.7,
    )
    ax.set_xticks(x, [CASE_STYLES[case_id]["short_label"] for case_id in grouped["case_id"]])
    ax.set_ylabel("Deviation from perfect fit")
    ax.set_title("All-Step Guidance: Error by Surrogate Training Regime")
    _style_axes(ax)
    ax.text(0.015, 0.96, "Lower is better", transform=ax.transAxes, ha="left", va="top", fontsize=10)
    ax.annotate(
        "",
        xy=(-0.09, 0.12),
        xytext=(-0.09, 0.88),
        xycoords="axes fraction",
        textcoords="axes fraction",
        arrowprops={"arrowstyle": "-|>", "lw": 1.8, "color": "#059669"},
        annotation_clip=False,
    )
    ax.text(-0.12, 0.11, "better", transform=ax.transAxes, rotation=90, ha="center", va="bottom", fontsize=9, color="#059669")
    ax.text(-0.12, 0.90, "worse", transform=ax.transAxes, rotation=90, ha="center", va="top", fontsize=9, color="#B45309")

    ymax = float(grouped["deviation_mean"].max() + grouped["deviation_std"].fillna(0.0).max())
    ax.set_ylim(0.0, ymax * 1.18)
    for bar, value in zip(bars, grouped["deviation_mean"], strict=True):
        ax.text(
            bar.get_x() + (bar.get_width() / 2.0),
            float(bar.get_height()) + (0.03 * ymax),
            f"{float(value):.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(ERROR_BAR_PDF)
    fig.savefig(ERROR_BAR_PNG, dpi=220)
    plt.close(fig)


def plot_tradeoff(case_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    for row in case_df.itertuples(index=False):
        ax.scatter(
            float(row.distributional_shift),
            float(row.deviation_from_perfect_fit),
            s=95,
            color=CASE_STYLES[row.case_id]["color"],
            edgecolor="black",
            linewidth=0.7,
            zorder=3,
        )

    offsets = {
        "unguided": (10, 10),
        "surrogate-clean": (12, 10),
        "surrogate-noisy": (12, -18),
        "surrogate-noisy+t": (12, 8),
    }
    for row in case_df.itertuples(index=False):
        dx, dy = offsets[row.case_id]
        ax.annotate(
            CASE_STYLES[row.case_id]["scatter_label"],
            (
                float(row.distributional_shift),
                float(row.deviation_from_perfect_fit),
            ),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.16", "fc": "white", "ec": "none", "alpha": 0.82},
        )

    ax.set_xlabel("Distributional shift (left is better)")
    ax.set_ylabel("Deviation from perfect fit (down is better)")
    ax.set_title("All-Step Guidance: Fit Error vs Distributional Shift")
    ax.grid(alpha=0.18, linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.annotate(
        "better",
        xy=(0.14, 0.12),
        xytext=(0.32, 0.28),
        xycoords="axes fraction",
        textcoords="axes fraction",
        arrowprops={"arrowstyle": "-|>", "lw": 1.8, "color": "#059669"},
        color="#059669",
        fontsize=10,
        ha="center",
    )
    ax.text(0.86, 0.88, "worse", transform=ax.transAxes, ha="center", va="center", fontsize=10, color="#B45309")
    fig.tight_layout()
    fig.savefig(TRADEOFF_PDF)
    fig.savefig(TRADEOFF_PNG, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="recompute summary CSV files from the saved checkpoints before plotting",
    )
    parser.add_argument(
        "--plots-only",
        action="store_true",
        help="redraw plots from the saved CSV files only",
    )
    args = parser.parse_args()

    if args.recompute and args.plots_only:
        raise SystemExit("choose either --recompute or --plots-only, not both")
    if args.plots_only and (not CASE_SUMMARY_CSV.exists() or not POCKET_SUMMARY_CSV.exists()):
        raise SystemExit("saved CSV files are missing; run with --recompute first")

    if args.recompute or not CASE_SUMMARY_CSV.exists() or not POCKET_SUMMARY_CSV.exists():
        sample_df, pocket_df, case_df, metadata = compute_outputs()
        save_outputs(sample_df=sample_df, pocket_df=pocket_df, case_df=case_df, metadata=metadata)
    else:
        case_df, pocket_df = load_saved_outputs()

    case_df, pocket_df = load_saved_outputs()
    plot_error_bars(case_df, pocket_df)
    plot_tradeoff(case_df)
    print(f"[thesis-figures] wrote {ERROR_BAR_PDF}")
    print(f"[thesis-figures] wrote {TRADEOFF_PDF}")


if __name__ == "__main__":
    main()
