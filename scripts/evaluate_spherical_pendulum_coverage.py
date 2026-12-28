import argparse
import importlib.util
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from run_final_benchmarks import state_difference

REPO = Path(__file__).resolve().parent.parent
BENCH_PATH = REPO / "scripts" / "run_final_benchmarks.py"
RESULTS = REPO / "results"
FIG_DIR = RESULTS / "figures" / "spherical_pendulum"
DTYPE = torch.float64

sys.path.insert(0, str(REPO / "src"))

from generate_spherical_pendulum import get_hamiltonian

MODEL_LABELS = {
    "gscd": "GSC-HNN",
    "gscd_nosplit": "GSC-no-split",
    "hnn": "HNN",
    "hnn_implicit": "HNN-Implicit",
    "hnn_symp": "HNN-sep-symp",
    "gsympnet": "G-SympNet",
    "node": "NODE",
}
COLORS = {
    "gscd": "#0072B2",
    "gscd_nosplit": "#CC79A7",
    "hnn": "#1B9E77",
    "hnn_implicit": "#7F3C8D",
    "hnn_symp": "#4C78A8",
    "gsympnet": "#6A3D9A",
    "node": "#D55E00",
}
MODEL_ORDER = [
    "gscd",
    "gscd_nosplit",
    "hnn",
    "hnn_implicit",
    "hnn_symp",
    "gsympnet",
    "node",
]

def finite_number(value):
    return value is not None and bool(np.isfinite(value))


def json_finite(value):
    if isinstance(value, dict):
        return {key: json_finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_finite(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def sha256_file(path):
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def load_benchmark_module():
    spec = importlib.util.spec_from_file_location("run_final_benchmarks", BENCH_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module

def checkpoint_path(model, seed):
    return REPO / "checkpoints" / "spherical_pendulum" / model / "multiseed" / f"seed_{seed}" / "best.pt"

def load_test_trajectories():
    data = torch.load(REPO / "data" / "spherical_pendulum" / "test.pt", map_location="cpu", weights_only=False)
    if data.ndim == 2:
        data = data.unsqueeze(0)
    return data.to(dtype=DTYPE)

def wrapped_error(pred: np.ndarray, gt: np.ndarray):
    return state_difference("spherical_pendulum", pred, gt)

def max_relative_drift(series):
    s0 = float(series[0])
    denom = max(abs(s0), 1e-12)
    return float(np.max(np.abs((series - s0) / denom)))

def symmetric_cloud_rmse(a: np.ndarray, b: np.ndarray):
    if len(a) == 0 or len(b) == 0:
        return np.nan
    d_ab = np.min(np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=-1), axis=1)
    d_ba = np.min(np.sum((b[:, None, :] - a[None, :, :]) ** 2, axis=-1), axis=1)
    return float(np.sqrt(0.5 * (d_ab.mean() + d_ba.mean())))

def phi_velocity(state: np.ndarray):
    theta = float(state[0])
    s = max(np.sin(theta), 1e-8)
    return float(state[3] / (s ** 2))

def initial_meridian_section(traj: np.ndarray):
    phi = traj[:, 1]
    shifted = phi - phi[0]
    levels = shifted / (2.0 * np.pi)
    points = []
    for idx in range(len(traj) - 1):
        lo = levels[idx]
        hi = levels[idx + 1]
        if hi <= lo:
            continue
        start = int(np.floor(lo)) + 1
        end = int(np.floor(hi))
        if end < start:
            continue
        for target in range(start, end + 1):
            target_phi = target * 2.0 * np.pi
            alpha = (target_phi - shifted[idx]) / max(shifted[idx + 1] - shifted[idx], 1e-12)
            state = traj[idx] + alpha * (traj[idx + 1] - traj[idx])
            if phi_velocity(state) <= 0.0:
                continue
            points.append([state[0], state[2]])
    if not points:
        return np.zeros((0, 2), dtype=np.float64)
    return np.asarray(points, dtype=np.float64)

def return_map_cloud(section: np.ndarray):
    if len(section) < 2:
        return np.zeros((0, 4), dtype=np.float64)
    return np.concatenate([section[:-1], section[1:]], axis=1)

def build_model_from_checkpoint(bench, ckpt_path, device, dim):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    saved = ckpt.get("args", {}) or {}
    if not isinstance(saved, dict):
        saved = vars(saved)
    fallback = ckpt_path.parents[2].name if ckpt_path.parent.parent.name == "multiseed" else ckpt_path.parent.name
    model_name = saved.get("model") or fallback
    config = {
        "model": model_name,
        "hidden": saved.get("hidden", 128),
        "sparsity": saved.get("sparsity", "dense"),
        "separable": bench.infer_separable(dict(ckpt, args=saved), dim),
        "implicit_max_iters": saved.get("implicit_max_iters", 5),
        "implicit_tol": saved.get("implicit_tol", 1e-6),
    }
    model = bench.build_model(model_name, dim, **{k: v for k, v in config.items() if k != "model"}).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    model._evaluation_configuration = config
    return model

def rollout(model, traj, dt, device):
    u = traj[0].unsqueeze(0).to(device)
    if hasattr(model, "prepare_initial_state"):
        u = model.prepare_initial_state(u)
    pred = []
    start = time.time()
    with torch.no_grad():
        for idx in range(len(traj)):
            pred.append(u.squeeze(0).detach().cpu().numpy())
            if idx < len(traj) - 1:
                u = model.step(u, dt)
    return np.stack(pred, axis=0), time.time() - start

def evaluate_pair(gt: np.ndarray, pred: np.ndarray, dt: float):
    gt = np.asarray(gt, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    if gt.ndim != 2 or gt.shape[1] != 4 or gt.shape != pred.shape or len(gt) == 0:
        raise ValueError("Expected aligned, nonempty spherical-pendulum trajectories with shape (time, 4)")
    if not np.isfinite(gt).all():
        raise ValueError("Reference trajectory contains nonfinite states; repair the reference data before scoring")
    finite_states = np.isfinite(pred).all(axis=1)
    bad_indices = np.flatnonzero(~finite_states)
    prediction_finite = len(bad_indices) == 0
    prefix_count = len(pred) if prediction_finite else int(bad_indices[0])
    gt_section = initial_meridian_section(gt)
    pred_section = initial_meridian_section(pred[:prefix_count]) if prefix_count else np.zeros((0, 2), dtype=np.float64)
    gt_return = return_map_cloud(gt_section)
    pred_return = return_map_cloud(pred_section)
    section_rmse = symmetric_cloud_rmse(pred_section, gt_section) if prediction_finite else np.nan
    return_rmse = symmetric_cloud_rmse(pred_return, gt_return) if prediction_finite else np.nan
    if prediction_finite:
        diff = wrapped_error(pred, gt)
        energy = np.asarray(get_hamiltonian(pred), dtype=np.float64)
        pphi = pred[:, 3]
        mse = float(np.mean(diff ** 2))
        energy_drift = max_relative_drift(energy)
        pphi_drift = max_relative_drift(pphi)
        abs_pphi_drift = float(np.max(np.abs(pphi - pphi[0])))
        phase_rmse = float(np.sqrt(np.mean(diff[:, 1] ** 2)))
        crossing_error = float(abs(len(pred_section) - len(gt_section)) / max(len(gt_section), 1))
    else:
        mse = energy_drift = pphi_drift = abs_pphi_drift = phase_rmse = crossing_error = np.nan
    return {
        "mse": mse,
        "max_energy_drift": energy_drift,
        "max_p_phi_drift": pphi_drift,
        "max_abs_p_phi_drift": abs_pphi_drift,
        "initial_abs_p_phi": float(abs(pred[0, 3])) if finite_number(pred[0, 3]) else np.nan,
        "phase_rmse": phase_rmse,
        "section_cloud_rmse": section_rmse,
        "return_map_cloud_rmse": return_rmse,
        "crossing_count_relerr": crossing_error,
        "num_section_crossings": int(len(pred_section)),
        "gt_num_section_crossings": int(len(gt_section)),
        "pred_num_section_crossings": int(len(pred_section)),
        "gt_num_return_points": int(len(gt_return)),
        "pred_num_return_points": int(len(pred_return)),
        "section_missing": not bool(prediction_finite and len(gt_section) and len(pred_section) and finite_number(section_rmse)),
        "return_missing": not bool(prediction_finite and len(gt_return) and len(pred_return) and finite_number(return_rmse)),
        "num_reference_section_crossings": int(len(gt_section)),
        "num_reference_return_pairs": int(len(gt_return)),
        "num_predicted_return_pairs": int(len(pred_return)),
        "reference_section_eligible": bool(len(gt_section) > 0),
        "reference_return_eligible": bool(len(gt_return) > 0),
        "section_comparison_available": bool(prediction_finite and len(gt_section) > 0 and len(pred_section) > 0 and finite_number(section_rmse)),
        "return_comparison_available": bool(prediction_finite and len(gt_return) > 0 and len(pred_return) > 0 and finite_number(return_rmse)),
        "prediction_status": "complete" if prediction_finite else "invalid_nonfinite",
        "first_nonfinite_prediction_index": None if prediction_finite else int(bad_indices[0]),
        "finite_prediction_prefix_state_count": prefix_count,
        "predicted_crossing_count_scope": "full_horizon" if prediction_finite else "finite_prefix_only",
        "eval_seconds": 0.0,
    }

def summarise(raw_rows):
    grouped = defaultdict(list)
    for row in raw_rows:
        grouped[row["model"]].append(row)

    fields = [
        "mse",
        "max_energy_drift",
        "max_p_phi_drift",
        "max_abs_p_phi_drift",
        "phase_rmse",
        "section_cloud_rmse",
        "return_map_cloud_rmse",
        "crossing_count_relerr",
    ]
    summary = []
    for model, rows in sorted(grouped.items(), key=lambda item: MODEL_ORDER.index(item[0]) if item[0] in MODEL_ORDER else len(MODEL_ORDER)):
        per_seed = defaultdict(list)
        seed_times = defaultdict(float)
        for row in rows:
            per_seed[row["seed"]].append(row)
            seed_times[row["seed"]] += row["eval_seconds"]
        step_counts = {r["steps"] for r in rows}
        if len(step_counts) != 1:
            raise ValueError(f"Mixed horizons for {model}: {sorted(step_counts)}")
        ic_counts = {str(seed): len(seed_rows) for seed, seed_rows in per_seed.items()}
        item = {
            "system": "spherical_pendulum",
            "model": model,
            "num_seeds": len(per_seed),
            "ic_per_seed": next(iter(ic_counts.values())) if len(set(ic_counts.values())) == 1 else None,
            "ic_count_by_seed": ic_counts,
            "seed_ids": sorted(int(seed) for seed in per_seed),
            "num_pairs": len(rows),
            "steps": rows[0]["steps"],
        }
        for field in fields:
            values = []
            for seed_rows in per_seed.values():
                vals = [r.get(field) for r in seed_rows if finite_number(r.get(field))]
                values.append(float(np.mean(vals)) if vals else np.nan)
            arr = np.asarray(values, dtype=float)
            arr = arr[np.isfinite(arr)]
            item[f"{field}_seed_mean"] = float(arr.mean()) if len(arr) else np.nan
            item[f"{field}_seed_std"] = float(arr.std(ddof=1)) if len(arr) > 1 else np.nan
            item[f"{field}_valid_count_by_seed"] = {
                str(seed): sum(finite_number(r.get(field)) for r in seed_rows)
                for seed, seed_rows in per_seed.items()
            }
            item[f"{field}_valid_seed_count"] = int(len(arr))
            item[f"{field}_valid_seeds"] = int(len(arr))
        coverage = {}
        for kind in ("section", "return"):
            eligible_key = f"reference_{kind}_eligible"
            available_key = f"{kind}_comparison_available"
            metric_key = "section_cloud_rmse" if kind == "section" else "return_map_cloud_rmse"
            eligible = sum(bool(r[eligible_key]) for r in rows)
            available = sum(bool(r[eligible_key] and r[available_key] and finite_number(r[metric_key])) for r in rows)
            coverage[kind] = {
                "reference_eligible_total": eligible,
                "reference_ineligible_total": len(rows) - eligible,
                "comparisons_available_total": available,
                "prediction_missing_on_eligible_total": eligible - available,
                "invalid_prediction_on_eligible_total": sum(bool(r[eligible_key] and r.get("prediction_status", "complete") != "complete") for r in rows),
                "availability_fraction": available / eligible if eligible else None,
                "by_seed": {
                    str(seed): {
                        "reference_eligible": sum(bool(r[eligible_key]) for r in seed_rows),
                        "available": sum(bool(r[eligible_key] and r[available_key] and finite_number(r[metric_key])) for r in seed_rows),
                    }
                    for seed, seed_rows in per_seed.items()
                },
            }
        item["coverage"] = coverage
        item["section_valid_pairs"] = coverage["section"]["comparisons_available_total"]
        item["return_valid_pairs"] = coverage["return"]["comparisons_available_total"]
        item["section_missing_pairs"] = len(rows) - item["section_valid_pairs"]
        item["return_missing_pairs"] = len(rows) - item["return_valid_pairs"]
        item["invalid_prediction_count"] = sum(r.get("prediction_status", "complete") != "complete" for r in rows)
        eval_arr = np.asarray(list(seed_times.values()), dtype=float)
        item["eval_seconds_seed_mean"] = float(eval_arr.mean())
        item["eval_seconds_seed_std"] = float(eval_arr.std(ddof=1)) if len(eval_arr) > 1 else np.nan
        summary.append(item)
    return summary

def write_outputs(raw_rows, summary_rows, argv, output_stem, metadata=None):
    RESULTS.mkdir(parents=True, exist_ok=True)
    out_json = RESULTS / f"{output_stem}.json"
    out_md = RESULTS / f"{output_stem}.md"
    payload = {
        "evaluation_schema": "spherical_pendulum_coverage_20261204",
        "evaluation_provenance": metadata or {},
        "command": argv,
        "section_definition": {
            "equation": "phi - phi_initial = 0 mod 2*pi",
            "orientation": "positive",
            "initial_crossing_excluded": True,
        },
        "state_error_definition": {
            "periodic_difference_interval": "[-pi, pi)",
            "periodic_indices": [1],
        },
        "raw": raw_rows,
        "summary": summary_rows,
    }
    out_json.write_text(json.dumps(json_finite(payload), indent=2, allow_nan=False))

    def cell(value, spec):
        if value is None or (isinstance(value, float) and not np.isfinite(value)):
            return "--"
        return f"{value:{spec}}"

    lines = [
        "# Spherical-pendulum invariant and meridian-return audit",
        "",
        "Section and return-map RMSE are conditional means over trajectories with a valid crossing set.",
        "",
        "| Model | Seeds | ICs/seed | Pairs | Sec valid / miss | Ret valid / miss | MSE | Energy drift | $p_\\phi$ drift | Section RMSE | Return-map RMSE | Crossing-count rel. err. |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary_rows:
        lines.append(
            f"| {MODEL_LABELS.get(row['model'], row['model'])} | {row['num_seeds']} | {row['ic_per_seed']} | {row['num_pairs']} | "
            f"{row['section_valid_pairs']} / {row['section_missing_pairs']} | "
            f"{row['return_valid_pairs']} / {row['return_missing_pairs']} | "
            f"{cell(row['mse_seed_mean'], '.4e')} +/- {cell(row['mse_seed_std'], '.2e')} | "
            f"{cell(row['max_energy_drift_seed_mean'], '.4e')} +/- {cell(row['max_energy_drift_seed_std'], '.2e')} | "
            f"{cell(row['max_p_phi_drift_seed_mean'], '.4e')} +/- {cell(row['max_p_phi_drift_seed_std'], '.2e')} | "
            f"{cell(row['section_cloud_rmse_seed_mean'], '.4e')} +/- {cell(row['section_cloud_rmse_seed_std'], '.2e')} | "
            f"{cell(row['return_map_cloud_rmse_seed_mean'], '.4e')} +/- {cell(row['return_map_cloud_rmse_seed_std'], '.2e')} | "
            f"{cell(row['crossing_count_relerr_seed_mean'], '.4e')} +/- {cell(row['crossing_count_relerr_seed_std'], '.2e')} |"
        )
    lines.extend(["", "Reference eligibility and conditional comparison coverage:", "",
                  "| Model | Section available / eligible | Return available / eligible | Reference without section / return | Invalid predictions |",
                  "| :--- | ---: | ---: | ---: | ---: |"])
    for row in summary_rows:
        sc, rc = row["coverage"]["section"], row["coverage"]["return"]
        lines.append(f"| {MODEL_LABELS.get(row['model'], row['model'])} | "
                     f"{sc['comparisons_available_total']} / {sc['reference_eligible_total']} | "
                     f"{rc['comparisons_available_total']} / {rc['reference_eligible_total']} | "
                     f"{sc['reference_ineligible_total']} / {rc['reference_ineligible_total']} | "
                     f"{row['invalid_prediction_count']} |")
    lines.extend(["", "Conditional means use seed-first averaging."])
    out_md.write_text("\n".join(lines) + "\n")
    return out_json, out_md

def plot_summary(summary_rows, output_stem):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    row_map = {row["model"]: row for row in summary_rows}
    metrics = [
        ("max_p_phi_drift_seed_mean", "max_p_phi_drift_seed_std", "$p_\\phi$ drift"),
        ("section_cloud_rmse_seed_mean", "section_cloud_rmse_seed_std", "Meridian section RMSE"),
        ("return_map_cloud_rmse_seed_mean", "return_map_cloud_rmse_seed_std", "Return-map RMSE"),
        ("crossing_count_relerr_seed_mean", "crossing_count_relerr_seed_std", "Crossing-count rel. err."),
    ]
    plt.rcParams.update({"font.family": "serif", "font.size": 10})
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.6), constrained_layout=True)
    for ax, (mean_key, std_key, title) in zip(axes.ravel(), metrics):
        models = [m for m in MODEL_ORDER if m in row_map]
        endpoints = []
        for x, model in enumerate(models):
            mean, std = row_map[model].get(mean_key), row_map[model].get(std_key)
            if not finite_number(mean):
                ax.text(x, 0.06, "NA", ha="center", transform=ax.get_xaxis_transform())
                continue
            if finite_number(std) and std < 0:
                raise ValueError(f"Negative SD for {model}/{mean_key}")
            error = float(std) if finite_number(std) else None
            endpoints.extend([float(mean) - (error or 0.0), float(mean) + (error or 0.0)])
            ax.errorbar(x, mean, yerr=error, fmt="o", capsize=3, color=COLORS[model])
        ax.set_xticks(np.arange(len(models)))
        ax.set_xticklabels([MODEL_LABELS[m] for m in models], rotation=18, ha="right")
        if endpoints and min(endpoints) > 0:
            ax.set_yscale("log")
            ax.set_ylim(min(endpoints) * 0.8, max(endpoints) * 1.2)
        elif endpoints:
            span = max(max(endpoints) - min(endpoints), abs(max(endpoints)) * 0.1, 1e-12)
            ax.set_ylim(min(0.0, min(endpoints)) - 0.05 * span, max(endpoints) + 0.1 * span)
        else:
            ax.set_ylim(0.0, 1.0)
        ax.set_title(title)
        ax.grid(True, axis="y", linestyle=":", alpha=0.35)
    out_pdf, out_png = FIG_DIR / f"{output_stem}.pdf", FIG_DIR / f"{output_stem}.png"
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_pdf, out_png

def main():
    parser = argparse.ArgumentParser(description="Evaluate spherical-pendulum invariant and meridian-return diagnostics.")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["gscd", "gscd_nosplit", "hnn", "hnn_implicit", "hnn_symp", "gsympnet", "node"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--output_stem", default="spherical_pendulum_coverage")
    parser.add_argument("--allow-missing-checkpoints", action="store_true", help="Record and explicitly allow a partial model/seed evaluation")
    args = parser.parse_args()

    bench = load_benchmark_module()
    device = torch.device(args.device)
    test_data = load_test_trajectories()
    dt = bench.SYSTEM_DT["spherical_pendulum"]
    raw_rows = []
    missing_checkpoints = []
    for model_name in args.models:
        for seed in args.seeds:
            ckpt_path = checkpoint_path(model_name, seed)
            if not ckpt_path.exists():
                if not args.allow_missing_checkpoints:
                    raise FileNotFoundError(f"Requested checkpoint is missing: {ckpt_path}; select available models/seeds or use --allow-missing-checkpoints")
                missing_checkpoints.append(str(ckpt_path))
                continue
            model = build_model_from_checkpoint(bench, ckpt_path, device, test_data.shape[-1])
            checkpoint_sha = sha256_file(ckpt_path)
            for ic_idx in range(len(test_data)):
                pred, elapsed = rollout(model, test_data[ic_idx], dt, device)
                metrics = evaluate_pair(test_data[ic_idx].numpy(), pred, dt)
                metrics["eval_seconds"] = elapsed
                raw_rows.append(
                    {
                        "system": "spherical_pendulum",
                        "model": model_name,
                        "seed": seed,
                        "ic_index": ic_idx,
                        "steps": int(test_data.shape[1] - 1),
                        "checkpoint": str(ckpt_path),
                        "checkpoint_sha256": checkpoint_sha,
                        "effective_model_configuration": model._evaluation_configuration,
                        "dt": float(dt),
                        **metrics,
                    }
                )

    summary_rows = summarise(raw_rows)
    metadata = {
        "requested_models": args.models, "requested_seeds": args.seeds,
        "missing_checkpoints": missing_checkpoints,
        "reference_data_path": str(REPO / "data" / "spherical_pendulum" / "test.pt"),
        "reference_data_sha256": sha256_file(REPO / "data" / "spherical_pendulum" / "test.pt"),
        "reference_shape": list(test_data.shape), "dt": float(dt),
        "weights_updated": False,
    }
    out_json, out_md = write_outputs(raw_rows, summary_rows, sys.argv, args.output_stem, metadata)
    out_pdf, _ = plot_summary(summary_rows, args.output_stem)
    print(f"Wrote {out_json}")
    print(f"Wrote {out_md}")
    print(f"Wrote {out_pdf}")

if __name__ == "__main__":
    main()
