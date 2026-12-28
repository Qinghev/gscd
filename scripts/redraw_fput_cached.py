from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
SCHEMA = "fput_cached_audit_20261204_v1"
MODEL_ORDER = ("gscd", "hnn", "node", "gsympnet")
LABELS = {"gscd": "GSC-HNN", "hnn": "HNN", "node": "NODE", "gsympnet": "G-SympNet"}
COLORS = {"gscd": "#0072B2", "hnn": "#009E73", "node": "#D55E00", "gsympnet": "#6A3D9A"}
MARKERS = ("o", "s", "^", "D", "P", "X", "v", "*")
METRICS = (
    "mse", "max_energy_drift", "mode1_energy_rmse",
    "first_recurrence_rel_error", "modal_spectrum_l1", "full_modal_spectrum_l1",
    "legacy_peak_time_rel_error",
)
PLOT_METRICS = METRICS[:6]
TITLES = {
    "mse": "Rollout MSE", "max_energy_drift": "Relative total-energy drift",
    "mode1_energy_rmse": "Mode-1 energy RMSE",
    "first_recurrence_rel_error": "Recurrence-time error (paired events)",
    "modal_spectrum_l1": "First-4 time-mean spectrum L1",
    "full_modal_spectrum_l1": "All-mode time-mean spectrum L1",
}
FULL_ALIAS = "modal_spectrum_all_modes_l1"


def finite_value(value, name="value"):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be a number or null, got {value!r}")
    value = float(value)
    return value if math.isfinite(value) else None


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def same(a, b):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=0.0)
    return a == b


def metric_value(row, metric, suffix=""):
    key = metric + suffix
    candidates = [key]
    if metric == "full_modal_spectrum_l1":
        candidates.append(FULL_ALIAS + suffix)
    found = [(k, finite_value(row[k], k)) for k in candidates if k in row]
    if len(found) > 1 and not same(found[0][1], found[1][1]):
        raise ValueError(f"Conflicting full-spectrum aliases: {found}")
    value = found[0][1] if found else None
    if value is not None and value < 0:
        raise ValueError(f"Negative nonnegative metric {key}: {value}")
    return value


def integer(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or int(value) != value:
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


def event_fields(row, side):
    flat = "gt" if side == "reference" else "pred"
    nested_key = f"{side}_recurrence_event"
    nested = row.get(nested_key)
    if nested is not None and not isinstance(nested, dict):
        raise ValueError(f"{nested_key} must be an object")
    nested = nested or {}
    flags = [row[f"{flat}_recurrence_detected"]] if f"{flat}_recurrence_detected" in row else []
    if "event_detected" in nested:
        flags.append(nested["event_detected"])
    if any(v is not None and not isinstance(v, bool) for v in flags):
        raise ValueError(f"{side} event flag must be boolean or null")
    if len(flags) == 2 and not same(flags[0], flags[1]):
        raise ValueError(f"Conflicting flat/nested {side} event flags")
    flag = flags[0] if flags else None
    times = []
    if f"{flat}_recurrence_time" in row:
        times.append(finite_value(row[f"{flat}_recurrence_time"], f"{flat}_recurrence_time"))
    if "time" in nested:
        times.append(finite_value(nested["time"], f"{nested_key}.time"))
    if len(times) == 2 and not same(times[0], times[1]):
        raise ValueError(f"Conflicting flat/nested {side} event times")
    time = times[0] if times else None
    if time is not None and (time < 0 or flag is False):
        raise ValueError(f"{side} event time contradicts its flag or is negative")
    status = nested.get("status", row.get(f"{flat}_recurrence_status"))
    return flag, time, status


def canonical_protocol(protocol):
    if not isinstance(protocol, dict):
        raise ValueError("A declared recurrence protocol must be an object")
    aliases = {
        "leave_threshold": "departure_fraction", "return_threshold": "recovery_fraction",
        "protocol_name": "name",
    }
    result = {}
    for key, value in protocol.items():
        if key in {"note", "description", "comment"}:
            continue
        key = aliases.get(key, key)
        value = json_safe(value)
        if key in result and not same(result[key], value):
            raise ValueError(f"Contradictory recurrence protocol aliases for {key}")
        result[key] = value
    return result


def merge_protocols(parts):
    result = {}
    for part in parts:
        for key, value in canonical_protocol(part).items():
            if key in result and not same(result[key], value):
                raise ValueError(f"Conflicting recurrence protocol value for {key}: {result[key]!r} vs {value!r}")
            result[key] = value
    return result


def check_protocols(payload, rows, warnings):
    global_parts = [payload[k] for k in ("recurrence_event_definition", "recurrence_protocol") if k in payload]
    global_protocol = merge_protocols(global_parts)
    effective = []
    for row in rows:
        parts = [global_protocol]
        parts.extend(row[k] for k in ("recurrence_event_definition", "recurrence_protocol") if k in row)
        for key in ("reference_recurrence_event", "predicted_recurrence_event"):
            event = row.get(key) or {}
            if isinstance(event, dict) and "protocol" in event:
                parts.append(event["protocol"])
        if "protocol" in row:
            parts.append(row["protocol"])
        effective.append(merge_protocols(parts))
    fingerprints = {json.dumps(p, sort_keys=True, allow_nan=False) for p in effective}
    if len(fingerprints) > 1:
        raise ValueError("Mixed or incompletely declared recurrence protocols in one input; use separate source files")
    schema = payload.get("evaluation_schema")
    row_schemas = {row["evaluation_schema"] for row in rows if row.get("evaluation_schema") is not None}
    if len(row_schemas) > 1 or (schema is not None and row_schemas and row_schemas != {schema}):
        raise ValueError("Conflicting evaluation_schema declarations")
    if schema is None and row_schemas and any(row.get("evaluation_schema") is None for row in rows):
        raise ValueError("Only some rows declare evaluation_schema; do not combine versioned and unversioned sources")
    if schema is None:
        warnings.append("Source has no evaluation_schema.")
    protocol = effective[0] if effective else global_protocol
    if not protocol:
        warnings.append("No recurrence protocol is recorded.")
    elif not any(k in protocol for k in ("start_rule", "warmup_fraction", "min_time")):
        warnings.append("Recorded recurrence protocol omits the warmup/starting-time rule.")
    for key in ("steps", "dt", "test_data_sha256", "reference_sha256", "dataset_id"):
        values = {json.dumps(json_safe(r[key]), sort_keys=True) for r in rows if r.get(key) is not None}
        if len(values) > 1:
            raise ValueError(f"Mixed {key} values in one cached comparison")
        if values and any(r.get(key) is None for r in rows):
            warnings.append(f"Some rows omit {key}; only declared values were checked.")
    return {"source_schema": schema, "declared_protocol": protocol, "status": "declared" if protocol else "unversioned_unknown"}


def coverage(rows, family, model, seed=None):
    gt_known = [r for r in rows if r["gt_recurrence_detected"] is not None]
    pred_known = [r for r in rows if r["pred_recurrence_detected"] is not None]
    pairs = [r for r in rows if r["gt_recurrence_detected"] is not None and r["pred_recurrence_detected"] is not None]
    count = lambda pred: sum(bool(pred(r)) for r in pairs) if pairs else None
    return {
        "family": family, "model": model, "seed": seed,
        "num_pairs": len(rows), "num_seeds": len({r["seed"] for r in rows}),
        "unique_reference_ics": len({r["ic_index"] for r in rows}),
        "gt_flag_available": len(gt_known), "pred_flag_available": len(pred_known),
        "paired_flags_available": len(pairs),
        "gt_events_detected": sum(r["gt_recurrence_detected"] for r in gt_known) if gt_known else None,
        "pred_events_detected": sum(r["pred_recurrence_detected"] for r in pred_known) if pred_known else None,
        "both_events_detected": count(lambda r: r["gt_recurrence_detected"] and r["pred_recurrence_detected"]),
        "reference_only_events": count(lambda r: r["gt_recurrence_detected"] and not r["pred_recurrence_detected"]),
        "prediction_only_events": count(lambda r: r["pred_recurrence_detected"] and not r["gt_recurrence_detected"]),
        "neither_detected": count(lambda r: not r["gt_recurrence_detected"] and not r["pred_recurrence_detected"]),
        "time_error_available": sum(r["first_recurrence_rel_error"] is not None for r in rows),
        "gt_invalid": sum(str(r.get("gt_recurrence_status", "")).startswith("invalid") for r in rows),
        "pred_invalid": sum(str(r.get("pred_recurrence_status", "")).startswith("invalid") for r in rows),
    }


def audit_raw(payload, rows, warnings):
    protocol = check_protocols(payload, rows, warnings)
    normalized, seen, references = [], set(), {}
    family_present = [isinstance(r.get("family"), str) and bool(r["family"]) for r in rows]
    if any(family_present) and not all(family_present):
        raise ValueError("Only some raw rows have a family label; no IC-order family inference is allowed")
    event_styles = []
    for index, original in enumerate(rows):
        if not isinstance(original, dict):
            raise ValueError(f"Raw row {index} is not an object")
        missing = [k for k in ("system", "model", "seed", "ic_index") if k not in original]
        if missing:
            raise ValueError(f"Raw row {index} lacks required keys {missing}")
        if original["system"] != "fput":
            raise ValueError("This tool only compares FPUT rows")
        row = {"system": "fput", "model": str(original["model"]),
               "seed": integer(original["seed"], "seed"), "ic_index": integer(original["ic_index"], "ic_index"),
               "family": original["family"] if all(family_present) else "all_ic"}
        key = tuple(row[k] for k in ("system", "model", "seed", "ic_index"))
        if key in seen:
            raise ValueError(f"Duplicate (system,model,seed,ic_index): {key}")
        seen.add(key)
        for metric in METRICS:
            row[metric] = metric_value(original, metric)
        for side, prefix in (("reference", "gt"), ("predicted", "pred")):
            flag, time, status = event_fields(original, side)
            row[f"{prefix}_recurrence_detected"] = flag
            row[f"{prefix}_recurrence_time"] = time
            row[f"{prefix}_recurrence_status"] = status
        gt, pred = row["gt_recurrence_detected"], row["pred_recurrence_detected"]
        event_styles.append(gt is not None or pred is not None)
        if gt is not None and pred is not None and not (gt and pred) and row["first_recurrence_rel_error"] is not None:
            raise ValueError(f"Finite paired event-time error without two detected events: {key}")
        ref_key = (row["system"], row["ic_index"])
        ref = {k: row[k] for k in ("family", "gt_recurrence_detected", "gt_recurrence_time", "gt_recurrence_status")}
        if ref_key in references:
            old = references[ref_key]
            for k in ("family", "gt_recurrence_detected", "gt_recurrence_time", "gt_recurrence_status"):
                if not same(old[k], ref[k]):
                    raise ValueError(f"Conflicting reference IC {ref_key}: {k} differs across model/seed rows")
        else:
            references[ref_key] = ref
        for k in ("steps", "dt", "checkpoint", "test_data_sha256", "prediction_status", "eval_seconds"):
            if k in original:
                row[k] = json_safe(original[k])
        normalized.append(row)
    if any(event_styles) and not all(event_styles):
        raise ValueError("Mixed rows with and without event flags; cannot merge event and unversioned time metrics")
    both_flags_complete = all(r["gt_recurrence_detected"] is not None and r["pred_recurrence_detected"] is not None for r in normalized)
    semantics = "paired_detected_events" if both_flags_complete else ("event_pairing_unverified" if all(event_styles) else "unversioned_time_metric")
    if semantics == "unversioned_time_metric":
        warnings.append("Event flags are absent: GT/pred/both counts stay unknown.")
    elif semantics == "event_pairing_unverified":
        warnings.append("Some rows record only one side's event flag: paired counts stay unknown where either flag is absent.")
    if any(r["gt_recurrence_detected"] is True and r["gt_recurrence_time"] is None for r in normalized):
        warnings.append("Some detected reference events lack cached times.")
    grouped = defaultdict(list)
    for row in normalized:
        grouped[(row["family"], row["model"])].append(row)
    summaries, seeds, coverages = [], [], []
    for (family, model), items in sorted(grouped.items()):
        by_seed = defaultdict(list)
        for row in items:
            by_seed[row["seed"]].append(row)
        ic_sets = {tuple(sorted(r["ic_index"] for r in sr)) for sr in by_seed.values()}
        if len(ic_sets) > 1:
            warnings.append(f"{family}/{model}: IC sets differ between seeds; conditional means and exact counts are reported.")
        coverages.append(coverage(items, family, model))
        for seed, sr in sorted(by_seed.items()):
            coverages.append(coverage(sr, family, model, seed))
        for metric in METRICS:
            means = []
            for seed, sr in sorted(by_seed.items()):
                values = [r[metric] for r in sr if r[metric] is not None]
                mean = float(np.mean(values)) if values else None
                seeds.append({"family": family, "model": model, "seed": seed, "metric": metric,
                              "mean": mean, "valid_ic_count": len(values), "total_ic_count": len(sr)})
                if mean is not None:
                    means.append(mean)
            summaries.append({"family": family, "model": model, "metric": metric,
                              "mean": float(np.mean(means)) if means else None,
                              "std": float(np.std(means, ddof=1)) if len(means) > 1 else None,
                              "valid_seed_count": len(means), "total_seed_count": len(by_seed),
                              "valid_pair_count": sum(r[metric] is not None for r in items), "total_pair_count": len(items),
                              "aggregation": "finite IC mean within each seed; equally weighted mean and sample SD across available seed means"})
    ref_rows = [{"system": key[0], "ic_index": key[1], **ref} for key, ref in sorted(references.items())]
    return {"source_mode": "raw_reaggregated", "protocol": protocol, "recurrence_metric_semantics": semantics,
            "raw": normalized, "seed_metrics": seeds, "summary": summaries, "coverage": coverages,
            "reference_ics": ref_rows}


def audit_summary(payload, rows, warnings):
    protocol = check_protocols(payload, rows, warnings)
    summaries, coverages, seen = [], [], set()
    for row in rows:
        model, family = str(row["model"]), str(row.get("family", "all_ic"))
        if row.get("system", "fput") != "fput":
            raise ValueError("This tool only compares FPUT rows")
        key = (family, model)
        if key in seen:
            raise ValueError(f"Duplicate summary model/family: {key}")
        seen.add(key)
        for metric in METRICS:
            mean, std = metric_value(row, metric, "_seed_mean"), metric_value(row, metric, "_seed_std")
            summaries.append({"family": family, "model": model, "metric": metric,
                              "mean": mean, "std": std if mean is not None else None,
                              "valid_seed_count": row.get(metric + "_valid_seed_count"),
                              "total_seed_count": row.get("num_seeds"), "valid_pair_count": None,
                              "total_pair_count": row.get("num_pairs"), "aggregation": "cached summary"})
        aliases = {"gt_events_detected": "recurrence_reference_eligible_count", "both_events_detected": "recurrence_both_detected_count"}
        counts = {}
        for field in ("gt_events_detected", "pred_events_detected", "both_events_detected"):
            vals = [row[k] for k in (field, aliases.get(field, "")) if k and k in row]
            if len(vals) > 1 and not same(vals[0], vals[1]):
                raise ValueError(f"Conflicting cached coverage aliases for {field}")
            counts[field] = integer(vals[0], field) if vals and vals[0] is not None else None
            if counts[field] is not None and counts[field] < 0:
                raise ValueError(f"Negative cached coverage count: {field}")
        if counts["both_events_detected"] is not None and any(counts[k] is not None and counts["both_events_detected"] > counts[k] for k in ("gt_events_detected", "pred_events_detected")):
            raise ValueError("Paired event count exceeds a marginal count")
        if counts["both_events_detected"] == 0 and metric_value(row, "first_recurrence_rel_error", "_seed_mean") is not None:
            raise ValueError("Finite paired event-time mean with both_events_detected=0 in summary-only input")
        total_pairs = row.get("num_pairs")
        if total_pairs is not None and any(v is not None and v > total_pairs for v in counts.values()):
            raise ValueError("Cached event count exceeds num_pairs")
        coverages.append({"family": family, "model": model, "seed": None, "num_pairs": row.get("num_pairs"),
                          "num_seeds": row.get("num_seeds"), "unique_reference_ics": row.get("ic_per_seed"), **counts})
    known = [c["both_events_detected"] is not None for c in coverages]
    if any(known) and not all(known):
        raise ValueError("Mixed event coverage availability in summary-only source")
    warnings.append("Summary-only input.")
    return {"source_mode": "summary_only_unverified", "protocol": protocol,
            "recurrence_metric_semantics": "paired_detected_events" if all(known) else "unversioned_time_metric",
            "raw": [], "seed_metrics": [], "summary": summaries, "coverage": coverages, "reference_ics": []}


def audit_payload(payload):
    if not isinstance(payload, dict):
        raise ValueError("Input JSON must be an object with raw or summary rows")
    warnings = []
    raw, summary = payload.get("raw"), payload.get("summary")
    if raw is not None and not isinstance(raw, list):
        raise ValueError("raw must be a list")
    if isinstance(raw, list) and raw:
        result = audit_raw(payload, raw, warnings)
    elif isinstance(summary, list) and summary:
        result = audit_summary(payload, summary, warnings)
    else:
        raise ValueError("Input has no nonempty raw or summary list")
    result.update({"audit_schema": SCHEMA, "warnings": warnings,
                   "events_recomputed": False, "models_loaded": False})
    return json_safe(result)


def ordered_models(models):
    return sorted(models, key=lambda m: (MODEL_ORDER.index(m) if m in MODEL_ORDER else len(MODEL_ORDER), m))


def set_scale(ax, values, lower_bounds=()):
    values = [float(v) for v in values if v is not None]
    if not values:
        ax.set_ylim(0, 1)
        ax.set_yticks([])
    elif all(v == 0 for v in values) and not any(v != 0 for v in lower_bounds):
        ax.set_ylim(-0.025, 0.1)
        ax.set_yticks([0.0, 0.05, 0.1])
    elif min(values) > 0 and (not lower_bounds or min(lower_bounds) > 0):
        ax.set_yscale("log")
    else:
        positives = [abs(v) for v in values if v != 0]
        threshold = min(positives) / 10.0 if positives else 1e-4
        ax.set_yscale("symlog", linthresh=max(threshold, 1e-15), linscale=1.0)


def plot_group(audit, family, output_dir, stem, raw=False):
    group = [r for r in audit["summary"] if r["family"] == family]
    models = ordered_models({r["model"] for r in group})
    counts = {r["model"]: r for r in audit["coverage"] if r["family"] == family and r.get("seed") is None}
    data = [r for r in audit["raw"] if r["family"] == family]
    seed_order = sorted({r["seed"] for r in data})
    seed_position = {s: i for i, s in enumerate(seed_order)}
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 7.0))
    fig.subplots_adjust(left=.075, right=.985, top=.85 if raw else .90, bottom=.14, hspace=.55, wspace=.30)
    for ax, metric in zip(axes.ravel(), PLOT_METRICS):
        values, lower = [], []
        for x, model in enumerate(models):
            points = [r for r in data if r["model"] == model and r[metric] is not None] if raw else []
            item = next(r for r in group if r["model"] == model and r["metric"] == metric)
            available = bool(points) if raw else item["mean"] is not None
            if raw:
                for j, row in enumerate(points):
                    jitter = 0.35 * ((j + .5) / max(len(points), 1) - .5)
                    ax.scatter(x + jitter, row[metric], s=22, c=COLORS.get(model, "#555555"),
                               marker=MARKERS[seed_position[row["seed"]] % len(MARKERS)],
                               edgecolors="black", linewidths=.25, alpha=.8)
                    values.append(row[metric])
            elif available:
                mean, std = item["mean"], item["std"]
                ax.errorbar([x], [mean], yerr=None if std is None else [std], fmt="o", capsize=4,
                            markersize=6, color=COLORS.get(model, "#555555"), ecolor=COLORS.get(model, "#555555"))
                values.append(mean)
                lower.append(mean - std if std is not None else mean)
            if not available:
                annotation = "N/A"
                if metric == "first_recurrence_rel_error":
                    paired = counts.get(model, {}).get("both_events_detected")
                    annotation += "\npaired=" + (str(paired) if paired is not None else "unknown")
                ax.text(x, .09, annotation, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8, color=".35")
        set_scale(ax, values, lower)
        ax.set_xlim(-.55, len(models) - .45)
        ax.set_xticks(range(len(models)), [LABELS.get(m, m) for m in models], rotation=12, fontsize=8)
        title = TITLES[metric]
        if metric == "first_recurrence_rel_error" and audit["recurrence_metric_semantics"] != "paired_detected_events":
            title = "Cached time metric (pairing unverified)" if audit["recurrence_metric_semantics"] == "event_pairing_unverified" else "Cached time metric (unversioned)"
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="y", which="both", linestyle=":", alpha=.35)
    detail = "raw seed–IC observations" if raw else "IC means within seed; mean ± sample SD across seeds"
    if audit["source_mode"] != "raw_reaggregated":
        detail = "cached summary only"
    fig.suptitle(f"Cached FPUT metrics | {family} | {detail}", y=.985, fontsize=11)
    if raw:
        handles = [Line2D([0], [0], marker=MARKERS[i % len(MARKERS)], linestyle="none", color=".35", label=f"seed {seed}") for i, seed in enumerate(seed_order)]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .94), ncol=min(len(handles), 8), frameon=False, fontsize=8)
    coverage_text = "; ".join(f"{LABELS.get(m,m)}: paired {counts[m].get('both_events_detected') if counts[m].get('both_events_detected') is not None else '?'}/{counts[m].get('num_pairs') if counts[m].get('num_pairs') is not None else '?'}" for m in models)
    fig.text(.5, .055, coverage_text, ha="center", fontsize=8)
    fig.text(.5, .025, "Missing values excluded with coverage reported; zero retained.", ha="center", fontsize=8)
    safe_family = "".join(c if c.isalnum() or c in "-_" else "_" for c in family)
    paths = []
    for suffix in ("pdf", "png"):
        path = output_dir / f"{stem}_{safe_family}_{'raw' if raw else 'summary'}.{suffix}"
        fig.savefig(path, dpi=240, bbox_inches="tight")
        paths.append(str(path))
    plt.close(fig)
    return paths


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        if not fields:
            handle.write("unavailable\n")
            return
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def audit_and_redraw(input_path: Path, output_dir: Path, *, stem=None) -> dict:
    input_path, output_dir = Path(input_path).resolve(), Path(output_dir).resolve()
    source = input_path.read_bytes()
    payload = json.loads(source)
    audit = audit_payload(payload)
    audit.update({"source_path": input_path.relative_to(REPO).as_posix() if input_path.is_relative_to(REPO) else input_path.name, "source_sha256": hashlib.sha256(source).hexdigest(),
                  "tool_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "source_command": payload.get("command")})
    stem = stem or f"{input_path.stem}_diagnostics"
    if Path(stem).name != stem or not stem:
        raise ValueError("stem must be a filename stem without directories")
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for kind in ("raw", "seed_metrics", "summary", "coverage", "reference_ics"):
        path = output_dir / f"{stem}_{kind}.csv"
        write_csv(path, audit[kind])
        outputs.append(str(path))
    for family in sorted({r["family"] for r in audit["summary"]}):
        outputs.extend(plot_group(audit, family, output_dir, stem))
        if audit["raw"]:
            outputs.extend(plot_group(audit, family, output_dir, stem, raw=True))
    out_json = output_dir / f"{stem}_audit.json"
    outputs.append(str(out_json))
    audit["outputs"] = [Path(p).name for p in outputs]
    out_json.write_text(json.dumps(json_safe(audit), indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    audit["outputs"] = outputs
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RESULTS / "gsympnet_fput_recurrence_5seed.json")
    parser.add_argument("--output-dir", "--output_dir", type=Path, default=RESULTS / "figures" / "fput")
    parser.add_argument("--stem", default="review_20261204_fput_cached")
    args = parser.parse_args()
    result = audit_and_redraw(args.input, args.output_dir, stem=args.stem)
    for warning in result["warnings"]:
        print("WARNING:", warning)
    print("Source SHA256:", result["source_sha256"])
    for path in result["outputs"]:
        print("Wrote", path)


if __name__ == "__main__":
    main()
