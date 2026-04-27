"""Farm-level EDA for grid-level FarmGuessr training tables.

This module reads a grid-level training table, applies one global MIN_SIZE filter,
prints compact farm-level statistics, and writes EDA plots/tables.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd


LOGGER = logging.getLogger("farmguessr_farm_eda")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_TABLE = PROJECT_ROOT / "outputs" / "grid_level" / "training_features_grid_level_200m.parquet"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "herd_grid_eda"
MIN_SIZE = 30.0


@dataclass
class EdaConfig:
    """Configuration for one farm-level EDA run."""

    input_table: Path = DEFAULT_INPUT_TABLE
    output_dir: Path = DEFAULT_OUTPUT_DIR
    min_size: float = MIN_SIZE
    max_scatter_points: int = 300_000
    random_seed: int = 42
    save_outputs: bool = True


def configure_logging() -> None:
    """Configure readable console logging."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def resolve_input_table(path: Path) -> Path:
    """Resolve canonical grid-level path and a legacy non-underscore variant."""

    if path.exists():
        return path
    alt_name = path.name.replace("_grid_level_", "_grid_level")
    alt = path.with_name(alt_name)
    if alt.exists():
        LOGGER.warning("Input table not found at %s; using %s", path, alt)
        return alt
    raise FileNotFoundError(f"Input table does not exist: {path}")


def validate_columns(df: pd.DataFrame, required: set[str], *, context: str) -> None:
    """Raise a clear error when required columns are missing."""

    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{context} is missing required columns: {missing}")


def apply_min_size_filter(df: pd.DataFrame, min_size: float) -> pd.DataFrame:
    """Apply the global herd-size threshold used by all stats and plots."""

    validate_columns(df, {"herd_size"}, context="Input table")
    return df.loc[pd.to_numeric(df["herd_size"], errors="coerce").ge(float(min_size))].copy()


def compute_global_stats(raw_df: pd.DataFrame, df: pd.DataFrame, min_size: float) -> dict[str, Any]:
    """Build top-level summary metrics."""

    size = pd.to_numeric(df["herd_size"], errors="coerce")
    positives = df["herd_type_label"].astype(str).ne("no_herd") if "herd_type_label" in df.columns else pd.Series(False, index=df.index)
    stats: dict[str, Any] = {
        "rows_before_filter": int(len(raw_df)),
        "rows_after_filter": int(len(df)),
        "rows_excluded": int(len(raw_df) - len(df)),
        "min_size_threshold": float(min_size),
        "distinct_herd_types": int(df["herd_type_label"].nunique(dropna=True)) if "herd_type_label" in df.columns else 0,
        "distinct_countries": int(df["country_code"].nunique(dropna=True)) if "country_code" in df.columns else 0,
        "positive_label_rows": int(positives.sum()),
        "positive_label_share": float(positives.mean()) if len(df) else float("nan"),
        "herd_size_min": float(size.min()) if len(df) else float("nan"),
        "herd_size_p25": float(size.quantile(0.25)) if len(df) else float("nan"),
        "herd_size_median": float(size.median()) if len(df) else float("nan"),
        "herd_size_p75": float(size.quantile(0.75)) if len(df) else float("nan"),
        "herd_size_p90": float(size.quantile(0.90)) if len(df) else float("nan"),
        "herd_size_p99": float(size.quantile(0.99)) if len(df) else float("nan"),
        "herd_size_mean": float(size.mean()) if len(df) else float("nan"),
        "herd_size_max": float(size.max()) if len(df) else float("nan"),
    }
    return stats


def grouped_stats(df: pd.DataFrame, group_col: str, top_n: int = 20) -> pd.DataFrame:
    """Compute grouped size/count summaries for one categorical column."""

    if group_col not in df.columns:
        return pd.DataFrame(columns=[group_col, "rows", "herd_size_sum", "herd_size_mean", "herd_size_median", "herd_size_p90"])

    tmp = df[[group_col, "herd_size"]].copy()
    tmp[group_col] = tmp[group_col].fillna("<missing>").astype(str)
    grouped = (
        tmp.groupby(group_col, dropna=False)["herd_size"]
        .agg(rows="size", herd_size_sum="sum", herd_size_mean="mean", herd_size_median="median", herd_size_p90=lambda s: s.quantile(0.90))
        .reset_index()
        .sort_values("rows", ascending=False)
    )
    return grouped.head(top_n)


def print_stats(global_stats: dict[str, Any], by_country: pd.DataFrame, by_type: pd.DataFrame) -> None:
    """Print compact EDA summary tables to stdout."""

    print("\n=== Farm EDA: Global Stats ===")
    for key in sorted(global_stats):
        print(f"{key}: {global_stats[key]}")

    print("\n=== Top Countries by Row Count ===")
    if by_country.empty:
        print("(country_code not available)")
    else:
        print(by_country.to_string(index=False))

    print("\n=== Top Herd Types by Row Count ===")
    if by_type.empty:
        print("(herd_type_label not available)")
    else:
        print(by_type.to_string(index=False))


def plot_herd_size_distribution(df: pd.DataFrame, output_dir: Path, *, save_outputs: bool = True) -> Path | None:
    """Plot log-scale herd size histogram."""

    output = output_dir / "herd_size_hist_log.png"
    size = np.log1p(pd.to_numeric(df["herd_size"], errors="coerce").to_numpy(dtype=float))
    size = size[np.isfinite(size)]
    # The plotting backend is selected at runtime in run_eda via the
    # `save_outputs` configuration. Import pyplot lazily to allow switching
    # the backend before the first pyplot import.
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(size, bins=80, color="#4C78A8", alpha=0.9)
    ax.set_title("Distribution of log1p(herd_size)")
    ax.set_xlabel("log1p(herd_size)")
    ax.set_ylabel("Row count")
    fig.tight_layout()
    if save_outputs:
        output_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=180)
        plt.close(fig)
        return output
    else:
        plt.show()
        plt.close(fig)
        return None


def plot_top_categories(df: pd.DataFrame, column: str, output_file: Path, *, top_n: int = 15, save_outputs: bool = True) -> Path | None:
    """Plot top-N category frequencies as a bar chart."""
    if column not in df.columns:
        return None
    counts = df[column].fillna("<missing>").astype(str).value_counts().head(top_n)
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(counts.index.to_list(), counts.to_numpy(), color="#72B7B2")
    ax.set_title(f"Top {top_n} values of {column}")
    ax.set_xlabel(column)
    ax.set_ylabel("Row count")
    ax.tick_params(axis="x", rotation=45, labelsize=9)
    if save_outputs:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(output_file, dpi=180)
        plt.close(fig)
        return output_file
    else:
        fig.tight_layout()
        plt.show()
        plt.close(fig)
        return None


def plot_numeric_correlation(df: pd.DataFrame, output_file: Path, *, save_outputs: bool = True) -> Path | None:
    """Plot correlation heatmap for a small farm-level numeric subset."""

    candidate_cols = [
        "herd_size",
        "population",
        "elev_mean",
        "slope_mean",
        "terrain_ruggedness",
        "dist_road_m",
        "dist_stream_m",
        "dist_village_m",
        "road_density_cell",
        "builtup_pct_cell",
    ]
    present_cols = [col for col in candidate_cols if col in df.columns]
    if len(present_cols) < 2:
        return None

    corr = df[present_cols].corr(numeric_only=True)
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr.to_numpy(), cmap="coolwarm", vmin=-1.0, vmax=1.0)
    ax.set_xticks(np.arange(len(present_cols)))
    ax.set_xticklabels(present_cols, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(present_cols)))
    ax.set_yticklabels(present_cols)
    ax.set_title("Correlation heatmap (selected numeric features)")
    fig.colorbar(im, ax=ax, shrink=0.85)
    if save_outputs:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(output_file, dpi=180)
        plt.close(fig)
        return output_file
    else:
        fig.tight_layout()
        plt.show()
        plt.close(fig)
        return None


def _sample_rows(df: pd.DataFrame, max_rows: int, random_seed: int) -> pd.DataFrame:
    """Sample rows deterministically to keep point-scatter plotting responsive."""

    if len(df) <= max_rows:
        return df
    return df.sample(n=max_rows, random_state=random_seed)


def plot_herd_locations(df: pd.DataFrame, output_dir: Path, *, max_scatter_points: int, random_seed: int, save_outputs: bool = True) -> dict[str, Path | None]:
    """Create location plots for herd points.

    The hexbin uses all available points. The point-scatter uses deterministic
    sampling for readability and rendering speed.
    """

    outputs: dict[str, Path] = {}
    if {"herd_long", "herd_lat"}.issubset(df.columns):
        x_col, y_col = "herd_long", "herd_lat"
        title_suffix = "(WGS84 lon/lat)"
    elif {"x_3035", "y_3035"}.issubset(df.columns):
        x_col, y_col = "x_3035", "y_3035"
        title_suffix = "(EPSG:3035)"
    else:
        return outputs

    coords = df[[x_col, y_col]].apply(pd.to_numeric, errors="coerce")
    coords = coords.dropna()
    if coords.empty:
        return outputs

    from matplotlib import pyplot as plt

    hexbin_file = output_dir / "herd_locations_hexbin.png"
    fig, ax = plt.subplots(figsize=(10, 8))
    hb = ax.hexbin(coords[x_col].to_numpy(), coords[y_col].to_numpy(), gridsize=180, mincnt=1, bins="log", cmap="viridis")
    ax.set_title(f"Herd location density {title_suffix}")
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    fig.colorbar(hb, ax=ax, label="log10(count)")
    fig.tight_layout()
    if save_outputs:
        output_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(hexbin_file, dpi=180)
        plt.close(fig)
        outputs["hexbin"] = hexbin_file
    else:
        plt.show()
        plt.close(fig)
        outputs["hexbin"] = None

    sampled = _sample_rows(coords, max_scatter_points, random_seed)
    scatter_file = output_dir / "herd_locations_scatter_sampled.png"
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(sampled[x_col], sampled[y_col], s=1.0, alpha=0.20, c="#4C78A8", linewidths=0)
    ax.set_title(f"Herd locations scatter (sampled) {title_suffix}")
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.text(
        0.01,
        0.01,
        f"sampled points={len(sampled):,}; total valid points={len(coords):,}",
        transform=ax.transAxes,
        fontsize=9,
        va="bottom",
    )
    fig.tight_layout()
    if save_outputs:
        output_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(scatter_file, dpi=180)
        plt.close(fig)
        outputs["scatter_sampled"] = scatter_file
    else:
        plt.show()
        plt.close(fig)
        outputs["scatter_sampled"] = None

    return outputs


def write_tables(
    global_stats: dict[str, Any],
    by_country: pd.DataFrame,
    by_type: pd.DataFrame,
    by_nuts3: pd.DataFrame,
    output_dir: Path,
    save_outputs: bool = True,
 ) -> dict[str, Path]:
    """Persist EDA summary artifacts."""

    files: dict[str, Path] = {}
    if not save_outputs:
        # Pretty-print instead of writing files
        print("\n=== Farm EDA: Global Stats (pretty) ===")
        print(json.dumps(global_stats, indent=2))
        print("\n=== Farm EDA: By Country (top) ===")
        if not by_country.empty:
            print(by_country.to_string(index=False))
        else:
            print("(country_code not available)")

        print("\n=== Farm EDA: By Herd Type (top) ===")
        if not by_type.empty:
            print(by_type.to_string(index=False))
        else:
            print("(herd_type_label not available)")

        print("\n=== Farm EDA: By NUTS3 (top) ===")
        if not by_nuts3.empty:
            print(by_nuts3.to_string(index=False))
        else:
            print("(nuts3_id not available)")
        return files

    output_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "global_stats": output_dir / "farm_eda_global_stats.json",
        "by_country": output_dir / "farm_eda_by_country.csv",
        "by_type": output_dir / "farm_eda_by_herd_type.csv",
        "by_nuts3": output_dir / "farm_eda_by_nuts3.csv",
    }
    files["global_stats"].write_text(json.dumps(global_stats, indent=2), encoding="utf-8")
    by_country.to_csv(files["by_country"], index=False)
    by_type.to_csv(files["by_type"], index=False)
    by_nuts3.to_csv(files["by_nuts3"], index=False)
    return files


def run_eda(config: EdaConfig) -> dict[str, Any]:
    """Run farm-level EDA from a grid-level training table."""

    input_table = resolve_input_table(config.input_table)
    LOGGER.info("Loading table: %s", input_table)
    raw_df = pd.read_parquet(input_table)
    validate_columns(raw_df, {"herd_size"}, context="Input table")

    filtered_df = apply_min_size_filter(raw_df, config.min_size)
    if filtered_df.empty:
        raise RuntimeError(
            f"No rows left after applying MIN_SIZE={config.min_size}. "
            "Lower --min-size or use a different input table."
        )

    global_stats = compute_global_stats(raw_df, filtered_df, config.min_size)
    by_country = grouped_stats(filtered_df, "country_code")
    by_type = grouped_stats(filtered_df, "herd_type_label")
    by_nuts3 = grouped_stats(filtered_df, "nuts3_id")

    # Select matplotlib backend before the first pyplot import in plotting
    if config.save_outputs:
        matplotlib.use("Agg")
    else:
        try:
            matplotlib.use(os.environ.get("MPLBACKEND", "TkAgg"))
        except Exception:
            matplotlib.use("Agg")
            LOGGER.warning(
                "Could not set interactive matplotlib backend; falling back to Agg. Plots may not be shown interactively."
            )

    table_files = write_tables(global_stats, by_country, by_type, by_nuts3, config.output_dir, save_outputs=config.save_outputs)

    plot_files: dict[str, str] = {}
    ph = plot_herd_size_distribution(filtered_df, config.output_dir, save_outputs=config.save_outputs)
    plot_files["herd_size_hist"] = str(ph) if ph is not None else "shown"
    pb = plot_top_categories(filtered_df, "country_code", config.output_dir / "country_code_top_counts.png", save_outputs=config.save_outputs)
    plot_files["country_bar"] = str(pb) if pb is not None else "shown"
    pt = plot_top_categories(filtered_df, "herd_type_label", config.output_dir / "herd_type_top_counts.png", save_outputs=config.save_outputs)
    plot_files["herd_type_bar"] = str(pt) if pt is not None else "shown"
    pc = plot_numeric_correlation(filtered_df, config.output_dir / "selected_numeric_correlation.png", save_outputs=config.save_outputs)
    plot_files["correlation"] = str(pc) if pc is not None else "shown"
    phl = plot_herd_locations(
        filtered_df,
        config.output_dir,
        max_scatter_points=config.max_scatter_points,
        random_seed=config.random_seed,
        save_outputs=config.save_outputs,
    )
    # plot_herd_locations returns dict[str, Path] when saving, otherwise dict of shown markers
    if isinstance(phl, dict):
        for k, v in phl.items():
            plot_files[k] = str(v) if v is not None else "shown"

    if config.save_outputs:
        print_stats(global_stats, by_country, by_type)

    return {
        "config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in asdict(config).items()
        },
        "input_table": str(input_table),
        "global_stats": global_stats,
        "tables": {key: str(value) for key, value in table_files.items()},
        "plots": {key: str(value) for key, value in plot_files.items()},
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI args for farm-level EDA."""

    parser = argparse.ArgumentParser(description="Farm-level EDA for grid-level FarmGuessr tables.")
    parser.add_argument("--input-table", type=Path, default=DEFAULT_INPUT_TABLE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--min-size",
        type=float,
        default=float(os.getenv("MIN_SIZE", MIN_SIZE)),
        help="Global MIN_SIZE threshold. Rows with herd_size < MIN_SIZE are excluded from all stats and plots.",
    )
    parser.add_argument(
        "--max-scatter-points",
        type=int,
        default=300_000,
        help="Max points in sampled scatter plot; hexbin still uses all points.",
    )
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not write output files; show plots interactively and pretty-print tables instead.",
    )
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> EdaConfig:
    """Build config from parsed CLI arguments."""

    return EdaConfig(
        input_table=args.input_table.expanduser(),
        output_dir=args.output_dir.expanduser(),
        min_size=float(args.min_size),
        max_scatter_points=int(args.max_scatter_points),
        random_seed=int(args.random_seed),
        save_outputs=not bool(getattr(args, "no_save", False)),
    )


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""

    configure_logging()
    args = parse_args(argv)
    config = config_from_args(args)
    result = run_eda(config)
    print("\n=== Farm EDA: Output Files ===")
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()

