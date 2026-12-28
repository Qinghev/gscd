from __future__ import annotations

import argparse
import json
import csv
import hashlib
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
MODEL_ORDER = (
    "gscd",
    "gscd_nosplit",
    "gsympnet",
    "hnn",
    "hnn_implicit",
    "hnn_symp",
    "node",
)
MODEL_LABELS = {
    "gscd": "GSC-HNN",
    "gscd_nosplit": "GSC-no-split",
    "gsympnet": "G-SympNet",
    "hnn": "HNN",
    "hnn_implicit": "HNN-Implicit",
    "hnn_symp": "HNN-sep-symp",
    "node": "NODE",
}
MODEL_COLORS = {
    "gscd": "#0072B2",
    "gscd_nosplit": "#CC79A7",
    "gsympnet": "#6A3D9A",
    "hnn": "#009E73",
    "hnn_implicit": "#7F3C8D",
    "hnn_symp": "#4C78A8",
    "node": "#D55E00",
}


def read_summary(path: Path) -> dict[str, dict]:
    path = Path(path)
    contents = path.read_bytes()
    payload = json.loads(contents)
    summary = payload["summary"]
    items = list(summary.items()) if isinstance(summary, dict) else [(r["model"], r) for r in summary]
    rows = {}
    provenance = payload.get("evaluation_provenance", {})
    for model, original in items:
        if model in rows:
            raise ValueError(f"Duplicate model {model!r} within {path}")
        row = dict(original)
        raw = [r for r in payload.get("raw", []) if r.get("model") == model]
        row["_input_path"] = (
            path.resolve().relative_to(REPO).as_posix() if path.resolve().is_relative_to(REPO) else path.name
        )
        row["_input_sha256"] = hashlib.sha256(contents).hexdigest()
        row["_raw_rows"] = raw
        row["_comparison_metadata"] = {
            "evaluation_schema": payload.get("evaluation_schema"),
            "section_definition": payload.get("section_definition"),
            "state_error_definition": payload.get("state_error_definition"),
            "reference_data_sha256": provenance.get(
                "reference_data_sha256", payload.get("reference_data_sha256")
            ),
            "dt": provenance.get("dt", payload.get("dt")),
        }
        if raw:
            row.setdefault("seed_ids", sorted({int(r["seed"]) for r in raw}))
            if all("ic_index" in r for r in raw):
                pairs = [(int(r["seed"]), int(r["ic_index"])) for r in raw]
                if len(pairs) != len(set(pairs)):
                    raise ValueError(f"Duplicate seed/IC rows for {model} in {path}")
                row["_pair_ids"] = sorted(pairs)
        rows[model] = row
    return rows


def merged_summary(paths: list[Path]) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for path in paths:
        incoming = read_summary(path)
        overlap = rows.keys() & incoming.keys()
        if overlap:
            raise ValueError(
                f"Duplicate models in {path}: {sorted(overlap)}. Select one authoritative file per model; "
                "later files must not silently overwrite earlier results."
            )
        rows.update(incoming)
    if "gscd" not in rows:
        raise KeyError("Missing spherical-pendulum summary for baseline model 'gscd'")
    for key in ("num_seeds", "ic_per_seed", "steps", "seed_ids", "_pair_ids"):
        known = {json.dumps(row[key], sort_keys=True) for row in rows.values() if row.get(key) is not None}
        if len(known) > 1:
            raise ValueError(
                f"Input summaries disagree on {key}; compare the same requested seed/IC population and horizon"
            )
    for key in (
        "evaluation_schema",
        "section_definition",
        "state_error_definition",
        "reference_data_sha256",
        "dt",
    ):
        values = [row["_comparison_metadata"].get(key) for row in rows.values()]
        known = {json.dumps(value, sort_keys=True) for value in values if value is not None}
        if len(known) > 1:
            raise ValueError(f"Input summaries disagree on {key}; resolve provenance before plotting ratios")
        if any(value is None for value in values):
            warnings.warn(
                f"Some input summaries lack {key}; full provenance equivalence cannot be verified from these files",
                stacklevel=2,
            )
    return rows


def normalized(rows: dict[str, dict], model: str, mean_key: str, std_key: str):
    denominator = rows["gscd"].get(mean_key)
    if denominator is None or not np.isfinite(denominator) or denominator <= 0:
        raise ValueError(f"No finite positive GSC-HNN normalization for {mean_key}")
    mean, std = rows[model].get(mean_key), rows[model].get(std_key)
    if mean is None or not np.isfinite(mean) or mean < 0:
        return None, None
    if std is not None and np.isfinite(std) and std < 0:
        raise ValueError(f"Negative standard deviation for {model}/{std_key}")
    return float(mean) / float(denominator), float(std) / float(
        denominator
    ) if std is not None and np.isfinite(std) else None


def cloud_coverage(row, kind):
    coverage = row.get("coverage", {}).get(kind)
    if coverage is not None:
        return dict(coverage, verification="explicit coverage metadata")
    raw = row.get("_raw_rows", [])
    gt_key = "gt_num_section_crossings" if kind == "section" else "gt_num_return_points"
    alternate = "num_reference_section_crossings" if kind == "section" else "num_reference_return_pairs"
    metric = "section_cloud_rmse" if kind == "section" else "return_map_cloud_rmse"
    if raw and all(gt_key in r or alternate in r for r in raw):
        eligible = [r for r in raw if r.get(gt_key, r.get(alternate, 0)) > 0]
        available = [r for r in eligible if r.get(metric) is not None and np.isfinite(r[metric])]
        return {
            "reference_eligible_total": len(eligible),
            "reference_ineligible_total": len(raw) - len(eligible),
            "comparisons_available_total": len(available),
            "prediction_missing_on_eligible_total": len(eligible) - len(available),
            "verification": (
                "reconstructed from recorded counts and finite scores; full-horizon validity unrecorded"
                if any("prediction_status" not in r for r in raw)
                else "reconstructed from raw rows"
            ),
        }
    return {
        "reference_eligible_total": None,
        "comparisons_available_total": row.get(f"{kind}_valid_pairs"),
        "prediction_missing_on_eligible_total": None,
        "verification": "reference eligibility unavailable in legacy summary",
    }


def render(rows: dict[str, dict], output_dir: Path, stem: str) -> list[Path]:
    models = [model for model in MODEL_ORDER if model in rows]
    if not models:
        raise KeyError("No spherical-pendulum summaries found")
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
    fig.subplots_adjust(left=0.15, right=0.98, top=0.82, bottom=0.21, wspace=0.16)
    y = np.arange(len(models), dtype=float)
    panels = (
        (axes[0], (("mse_seed_mean", "mse_seed_std", "o", 0.0, "mse"),), "Rollout MSE"),
        (
            axes[1],
            (
                ("section_cloud_rmse_seed_mean", "section_cloud_rmse_seed_std", "o", -0.17, "section"),
                ("return_map_cloud_rmse_seed_mean", "return_map_cloud_rmse_seed_std", "s", 0.17, "return"),
            ),
            "Initial-meridian geometry",
        ),
        (
            axes[2],
            (("max_p_phi_drift_seed_mean", "max_p_phi_drift_seed_std", "o", 0.0, "momentum"),),
            r"$p_\phi$ drift",
        ),
    )
    audit_entries = []
    for ax, series, title in panels:
        endpoints = []
        for mean_key, std_key, marker, offset, label in series:
            for index, model in enumerate(models):
                reason = None
                try:
                    ratio, error = normalized(rows, model, mean_key, std_key)
                except ValueError as exc:
                    if "Negative standard deviation" in str(exc):
                        raise
                    ratio, error, reason = None, None, str(exc)
                if ratio is None:
                    reason = reason or "mean unavailable"
                    ax.text(
                        0.96,
                        y[index] + offset,
                        "NA",
                        transform=ax.get_yaxis_transform(),
                        ha="right",
                        va="center",
                        fontsize=6.2,
                        color=MODEL_COLORS[model],
                    )
                else:
                    if error is None:
                        reason = "mean available; SD unavailable"
                    endpoints.extend([ratio - (error or 0.0), ratio + (error or 0.0)])
                    ax.errorbar(
                        ratio,
                        y[index] + offset,
                        xerr=error,
                        fmt=marker,
                        markersize=4.0,
                        color=MODEL_COLORS[model],
                        markeredgecolor="black",
                        markeredgewidth=0.3,
                        elinewidth=0.8,
                        capsize=1.5,
                    )
                audit_entries.append(
                    {
                        "model": model,
                        "metric": label,
                        "ratio": ratio,
                        "scaled_seed_sd": error,
                        "status": reason or "available",
                    }
                )
        ax.axvline(1.0, color="0.35", linewidth=0.8, linestyle=":")
        if endpoints and min(endpoints) > 0:
            ax.set_xscale("log", base=2)
            lo, hi = min(0.8, min(endpoints) * 0.8), max(1.2, max(endpoints) * 1.2)
            powers = np.arange(int(np.floor(np.log2(lo))), int(np.ceil(np.log2(hi))) + 1)
            stride = max(1, int(np.ceil(len(powers) / 6)))
            ticks = sorted({float(2.0**p) for p in powers[::stride] if lo <= 2.0**p <= hi} | {1.0})
            if len(ticks) < 2:
                ticks = [lo, 1.0, hi]
            ax.set_xticks(ticks)
            ax.set_xticklabels([f"{tick:.3g}" for tick in ticks])
            ax.set_xlim(lo, hi)
        elif endpoints:
            lo, hi = min(0.0, min(endpoints)), max(1.0, max(endpoints))
            span = max(hi - lo, 0.1)
            ax.set_xlim(lo - 0.06 * span, hi + 0.06 * span)
            ax.axvline(0.0, color="0.75", linewidth=0.6)
        else:
            ax.set_xlim(0.5, 1.5)
        ax.set_xlabel(
            "ratio to GSC-HNN (log$_2$)" if ax.get_xscale() == "log" else "ratio to GSC-HNN (linear)"
        )
        ax.grid(True, axis="x", which="major", linestyle=":", alpha=0.3)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([MODEL_LABELS[model] for model in models])
    axes[0].invert_yaxis()
    handles = [
        Line2D([0], [0], marker="o", linestyle="none", color="black", markersize=4, label="section"),
        Line2D([0], [0], marker="s", linestyle="none", color="black", markersize=4, label="return"),
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.58, 0.98), ncol=2, frameon=False, fontsize=8
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for suffix in ("pdf", "png"):
        target = output_dir / f"{stem}.{suffix}"
        fig.savefig(target, dpi=300)
        outputs.append(target)
    plt.close(fig)
    coverage_rows = []
    for model in models:
        for kind in ("section", "return"):
            cov = cloud_coverage(rows[model], kind)
            coverage_rows.append(
                {
                    "model": model,
                    "geometry_metric": kind,
                    "available": cov.get("comparisons_available_total"),
                    "reference_eligible": cov.get("reference_eligible_total"),
                    "reference_ineligible": cov.get("reference_ineligible_total"),
                    "prediction_unavailable_on_eligible": cov.get("prediction_missing_on_eligible_total"),
                    "verification": cov.get("verification"),
                    "source": rows[model].get("_input_path"),
                }
            )
    coverage_path = output_dir / f"{stem}_coverage.csv"
    with coverage_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(coverage_rows[0]))
        writer.writeheader()
        writer.writerows(coverage_rows)
    audit_path = output_dir / f"{stem}_plot_audit.json"
    audit_path.write_text(
        json.dumps(
            {
                "plot_schema": "spherical_dotplot_20261204",
                "normalization": (
                    "each metric divided by the fixed GSC-HNN mean; SD scaled by that fixed denominator, "
                    "not a confidence interval for a random ratio"
                ),
                "axis_policy": (
                    "log only when every arithmetic mean-SD endpoint is positive; otherwise linear, "
                    "including zero and negative endpoints"
                ),
                "input_sources": {
                    model: {
                        "path": rows[model].get("_input_path"),
                        "sha256": rows[model].get("_input_sha256"),
                        "comparison_metadata": rows[model].get("_comparison_metadata"),
                    }
                    for model in models
                },
                "entries": audit_entries,
                "coverage": coverage_rows,
            },
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    return outputs + [coverage_path, audit_path]


def figure4_summary(path: Path):
    """Average over 20 initial conditions per seed, then over five seeds."""
    with path.open(encoding="utf-8", newline="") as stream:
        raw = list(csv.DictReader(stream))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    source = path.relative_to(REPO).as_posix() if path.is_relative_to(REPO) else path.name
    rows, table = {}, []
    groups = {model: [] for model in MODEL_ORDER}
    for model in MODEL_ORDER:
        rows[model] = {
            "_input_path": source,
            "_input_sha256": digest,
            "_comparison_metadata": {"evaluation_schema": "figure4_rollouts"},
        }
        for seed in range(5):
            group = [r for r in raw if r["model"] == model and int(r["seed"]) == seed]
            if sorted(int(r["ic"]) for r in group) != list(range(20)):
                raise ValueError(f"Expected ICs 0-19 exactly once for {model}, seed {seed}")
            groups[model].append(group)

    for metric in ("mse", "section_cloud_rmse", "return_map_cloud_rmse", "max_p_phi_drift"):
        for model, row in rows.items():
            means, counts = [], []
            for seed, group in enumerate(groups[model]):
                values = np.array([float(r[metric]) for r in group])
                valid = values[~np.isnan(values)]
                if not valid.size or not np.isfinite(valid).all():
                    raise ValueError(f"Invalid {metric} for {model}, seed {seed}")
                means.append(float(valid.mean()))
                counts.append(len(valid))
            mean_key, sd_key = metric + "_seed_mean", metric + "_seed_std"
            row[mean_key] = float(np.mean(means))
            row[sd_key] = float(np.std(means, ddof=1))
            # The CSV reports valid comparisons but lacks reference eligibility.
            if metric in ("section_cloud_rmse", "return_map_cloud_rmse"):
                row[metric.split("_")[0] + "_valid_pairs"] = sum(counts)
            ratio, scaled_sd = normalized(rows, model, mean_key, sd_key)
            table.append(dict(
                model=MODEL_LABELS[model], checkpoint_model=model, metric=metric,
                mean=row[mean_key], sample_sd=row[sd_key], reference_mean=rows["gscd"][mean_key],
                normalized_mean=ratio, normalized_sd=scaled_sd, eligible_rollouts=sum(counts),
                **{f"n_seed_{i}": value for i, value in enumerate(counts)},
                **{f"mean_seed_{i}": value for i, value in enumerate(means)},
            ))
    return rows, table


def main() -> None:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--inputs", nargs="+", type=Path, help="Evaluation JSON summaries.")
    source.add_argument("--rollouts", type=Path, help="Rollout CSV for Figure 4 and figure4_values.csv.")
    parser.add_argument(
        "--output-dir", "--out",
        type=Path,
        default=RESULTS / "figures" / "spherical_pendulum",
    )
    parser.add_argument("--stem", help="Override the PDF and PNG filename stem.")
    args = parser.parse_args()

    if args.inputs is None and args.rollouts is None:
        summary = RESULTS / "spherical_pendulum_meridian_review_20261204.json"
        if summary.is_file():
            args.inputs = [summary]
    if args.inputs:
        rows = merged_summary(args.inputs)
        stem = "spherical_pendulum_metric_dotplot_review_20261204"
    else:
        path = args.rollouts or RESULTS / "spherical_pendulum" / "rollouts.csv"
        rows, table = figure4_summary(path.resolve())
        stem = "spherical_pendulum_metric_dotplot_with_gsympnet_5seed"
    for output in render(rows, args.output_dir, args.stem or stem):
        print(f"Wrote {output}")
    if args.rollouts:
        target = args.output_dir / "figure4_values.csv"
        with target.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
        print(f"Wrote {target}")


if __name__ == "__main__":
    main()
