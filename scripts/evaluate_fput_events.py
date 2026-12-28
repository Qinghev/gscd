import argparse
import importlib.util
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
try:
    import torch
except ImportError as exc:
    raise ImportError("Full FPUT evaluation requires PyTorch and the original project. Use redraw_fput_cached.py for cached JSON without models.") from exc

REPO = Path(__file__).resolve().parent.parent
BENCH_PATH = REPO / "scripts" / "run_final_benchmarks.py"
RESULTS = REPO / "results"
FIG_DIR = RESULTS / "figures" / "fput"
DTYPE = torch.float64

MODEL_LABELS = {"gscd": "GSC-HNN", "hnn": "HNN", "node": "NODE", "gsympnet": "G-SympNet"}
COLORS = {"gscd": "#0072B2", "hnn": "#009E73", "node": "#D55E00", "gsympnet": "#6A3D9A"}


EVENT_DEFINITION = {
    "name": "uploaded_warmup_v1",
    "leave_threshold": 0.8,
    "return_threshold": 0.9,
    "start_rule": "max(10, floor(0.05 * number_of_stored_states))",
    "warmup_fraction": 0.05,
    "warmup_min_samples": 10,
    "departure_rule": "first energy[i] < leave_threshold * energy[0] for i >= start",
    "peak_rule": "first later interior i with energy[i] > energy[i-1] and energy[i] >= energy[i+1] and energy[i] >= return_threshold * energy[0]",
    "endpoint_rule": "last stored state cannot be a peak",
    "plateau_rule": "first point with strict increase on the left and nonincrease on the right; no complete-plateau confirmation",
    "normalization": "each reference/prediction series uses its own initial mode-1 energy",
}


def finite_number(value):
    return value is not None and isinstance(value, (int, float, np.number)) and bool(np.isfinite(value))


def json_finite(value):
    if isinstance(value, dict):
        return {str(k): json_finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_finite(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_benchmark_module():
    if not BENCH_PATH.is_file():
        raise FileNotFoundError(f"Missing original benchmark loader {BENCH_PATH}; cached redrawing does not require it.")
    spec = importlib.util.spec_from_file_location("run_final_benchmarks", BENCH_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module

def checkpoint_path(model, seed):
    return REPO / "checkpoints" / "fput" / model / "multiseed" / f"seed_{seed}" / "best.pt"

def load_test_trajectories(path_str=None):
    if path_str is None:
        path = REPO / "data" / "fput" / "test_recurrence.pt"
    else:
        path = Path(path_str)
        if not path.is_absolute():
            path = REPO / path
    data = torch.load(path, map_location="cpu", weights_only=False).to(dtype=DTYPE)
    if data.ndim == 2:
        data = data.unsqueeze(0)
    if data.ndim != 3 or data.shape[0] == 0 or data.shape[1] < 3 or data.shape[-1] % 2:
        raise ValueError(f"Expected nonempty IC x time x (q,p) reference tensor, got {tuple(data.shape)}")
    if not bool(torch.isfinite(data).all()):
        raise ValueError("Reference data contains nonfinite values; do not classify invalid reference data as no recurrence")
    return path, data

def build_model(bench, ckpt_path, dim, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    args = ckpt.get("args", {}) or {}
    if not isinstance(args, dict):
        args = vars(args)
    ckpt = dict(ckpt, args=args)
    fallback = ckpt_path.parents[2].name if ckpt_path.parent.parent.name == "multiseed" else ckpt_path.parent.name
    model_name = args.get("model") or fallback
    configuration = {
        "model": model_name,
        "hidden": args.get("hidden", 128),
        "separable": bench.infer_separable(ckpt, dim),
        "sparsity": args.get("sparsity", "dense"),
        "implicit_max_iters": args.get("implicit_max_iters", 5),
        "implicit_tol": args.get("implicit_tol", 1e-6),
    }
    model = bench.build_model(
        model_name,
        dim,
        **{key: value for key, value in configuration.items() if key != "model"},
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    model._evaluation_configuration = configuration
    return model, ckpt, model_name

def modal_basis(n_particles: int):
    j = np.arange(1, n_particles + 1, dtype=np.float64)[:, None]
    k = np.arange(1, n_particles + 1, dtype=np.float64)[None, :]
    basis = np.sqrt(2.0 / (n_particles + 1.0)) * np.sin(np.pi * j * k / (n_particles + 1.0))
    omega = 2.0 * np.sin(np.pi * np.arange(1, n_particles + 1, dtype=np.float64) / (2.0 * (n_particles + 1.0)))
    return basis, omega

def modal_energies(traj):
    n_particles = traj.shape[-1] // 2
    basis, omega = modal_basis(n_particles)
    q = traj[:, :n_particles]
    p = traj[:, n_particles:]
    q_modes = q @ basis
    p_modes = p @ basis
    return 0.5 * (p_modes ** 2 + (omega[None, :] ** 2) * (q_modes ** 2))

def legacy_first_recurrence_time(mode1_energy, dt):
    start = max(10, int(0.05 * len(mode1_energy)))
    target = 0.9 * float(mode1_energy[0])
    peaks = []
    for idx in range(start + 1, len(mode1_energy) - 1):
        if mode1_energy[idx] >= mode1_energy[idx - 1] and mode1_energy[idx] >= mode1_energy[idx + 1]:
            peaks.append(idx)
    for idx in peaks:
        if mode1_energy[idx] >= target:
            return idx * dt
    fallback = start + int(np.argmax(mode1_energy[start:]))
    return fallback * dt

def first_recurrence_time(mode1_energy, dt, leave_threshold=0.8, return_threshold=0.9):
    n = len(mode1_energy)
    if n < 3 or not np.isfinite(mode1_energy).all():
        return None
    e0 = float(mode1_energy[0])
    if e0 <= 0.0:
        return None
    start = max(10, int(0.05 * n))
    left_idx = None
    for idx in range(start, n):
        if float(mode1_energy[idx]) < leave_threshold * e0:
            left_idx = idx
            break
    if left_idx is None:
        return None
    for idx in range(left_idx + 1, n - 1):
        if mode1_energy[idx] > mode1_energy[idx - 1] and mode1_energy[idx] >= mode1_energy[idx + 1]:
            if float(mode1_energy[idx]) >= return_threshold * e0:
                return idx * dt
    return None

def evaluate_trajectory(bench, model, traj, device):
    dt = bench.SYSTEM_DT["fput"]
    gt_np = traj.cpu().numpy()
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
    pred_np = np.stack(pred, axis=0)
    elapsed = time.time() - start
    pred_energy = np.array([bench.energy_fn("fput", u_state) for u_state in pred_np])
    e0 = pred_energy[0]

    gt_modes = modal_energies(gt_np)
    pred_modes = modal_energies(pred_np)
    gt_mode1 = gt_modes[:, 0]
    pred_mode1 = pred_modes[:, 0]

    gt_spec = gt_modes[:, :4].mean(axis=0)
    pred_spec = pred_modes[:, :4].mean(axis=0)
    gt_spec /= max(gt_spec.sum(), 1e-12)
    pred_spec /= max(pred_spec.sum(), 1e-12)

    gt_full_spec = gt_modes.mean(axis=0)
    pred_full_spec = pred_modes.mean(axis=0)
    gt_full_spec /= max(gt_full_spec.sum(), 1e-12)
    pred_full_spec /= max(pred_full_spec.sum(), 1e-12)

    gt_trec = first_recurrence_time(gt_mode1, dt)
    pred_trec = first_recurrence_time(pred_mode1, dt)
    legacy_defined = len(gt_mode1) > max(10, int(0.05 * len(gt_mode1)))
    gt_legacy = legacy_first_recurrence_time(gt_mode1, dt) if legacy_defined else None
    pred_legacy = legacy_first_recurrence_time(pred_mode1, dt) if legacy_defined and np.isfinite(pred_mode1).all() else None

    rec_err = None
    if gt_trec is not None and pred_trec is not None:
        rec_err = float(abs(pred_trec - gt_trec) / max(abs(gt_trec), dt))

    return {
        "steps": int(len(traj) - 1),
        "dt": float(dt),
        "recurrence_start_index": max(10, int(0.05 * len(traj))),
        "prediction_status": "complete_finite" if bool(np.isfinite(pred_np).all()) else "invalid_nonfinite",
        "gt_recurrence_status": "detected" if gt_trec is not None else "not_detected_cause_not_resolved",
        "pred_recurrence_status": ("detected" if pred_trec is not None else "not_detected_cause_not_resolved") if bool(np.isfinite(pred_mode1).all()) else "invalid_nonfinite_series",
        "mse": float(np.mean((pred_np - gt_np) ** 2)),
        "max_energy_drift": float(np.max(np.abs((pred_energy - e0) / (e0 + 1e-12)))),
        "mode1_energy_rmse": float(np.sqrt(np.mean((pred_mode1 - gt_mode1) ** 2))),
        "first_recurrence_rel_error": rec_err,
        "gt_recurrence_detected": bool(gt_trec is not None),
        "pred_recurrence_detected": bool(pred_trec is not None),
        "gt_recurrence_time": float(gt_trec) if gt_trec is not None else None,
        "pred_recurrence_time": float(pred_trec) if pred_trec is not None else None,
        "legacy_peak_time_rel_error": float(abs(pred_legacy - gt_legacy) / max(abs(gt_legacy), dt)) if gt_legacy is not None and pred_legacy is not None else None,
        "modal_spectrum_l1": float(np.sum(np.abs(pred_spec - gt_spec))),
        "full_modal_spectrum_l1": float(np.sum(np.abs(pred_full_spec - gt_full_spec))),
        "eval_seconds": elapsed,
    }

def summarise(rows):
    grouped = defaultdict(list)
    seen = set()
    for row in rows:
        key = (row["system"], row["model"], row["seed"], row["ic_index"])
        if key in seen:
            raise ValueError(f"Duplicate result key: {key}")
        seen.add(key)
        grouped[(row["system"], row["model"])].append(row)
    fields = ["mse", "max_energy_drift", "mode1_energy_rmse", "first_recurrence_rel_error",
              "modal_spectrum_l1", "full_modal_spectrum_l1", "legacy_peak_time_rel_error", "eval_seconds"]
    summary = []
    for (system, model), items in sorted(grouped.items()):
        by_seed = defaultdict(list)
        for item in items:
            by_seed[item["seed"]].append(item)
        ic_counts = {str(seed): len(seed_rows) for seed, seed_rows in by_seed.items()}
        unique_counts = set(ic_counts.values())
        row = {"system": system, "model": model, "num_seeds": len(by_seed),
               "seed_ids": sorted(by_seed), "ic_per_seed": next(iter(unique_counts)) if len(unique_counts) == 1 else None,
               "ic_count_by_seed": ic_counts, "steps": int(items[0]["steps"]), "num_pairs": len(items),
               "gt_events_detected": sum(bool(r["gt_recurrence_detected"]) for r in items),
               "pred_events_detected": sum(bool(r["pred_recurrence_detected"]) for r in items),
               "both_events_detected": sum(bool(r["gt_recurrence_detected"] and r["pred_recurrence_detected"]) for r in items),
               "invalid_prediction_count": sum(r.get("prediction_status", "complete_finite") != "complete_finite" for r in items)}
        for field in fields:
            seed_values, valid_counts = [], {}
            for seed, seed_rows in by_seed.items():
                values = [r.get(field) for r in seed_rows if finite_number(r.get(field))]
                valid_counts[str(seed)] = len(values)
                if values:
                    seed_values.append(float(np.sum(values) if field == "eval_seconds" else np.mean(values)))
            row[field + "_seed_mean"] = float(np.mean(seed_values)) if seed_values else None
            row[field + "_seed_std"] = float(np.std(seed_values, ddof=1)) if len(seed_values) > 1 else None
            row[field + "_valid_seed_count"] = len(seed_values)
            row[field + "_valid_count_by_seed"] = valid_counts
        summary.append(row)
    return summary

def write_outputs(raw_rows, summary_rows, output_stem, argv, source_metadata=None):
    RESULTS.mkdir(parents=True, exist_ok=True)
    out_json = RESULTS / f"{output_stem}.json"
    out_md = RESULTS / f"{output_stem}.md"
    payload = {
        "command": argv,
        "evaluation_schema": "uploaded_warmup_v1",
        "recurrence_event_definition": EVENT_DEFINITION,
        "source_metadata": source_metadata or {},
        "raw": raw_rows,
        "summary": summary_rows,
    }
    out_json.write_text(json.dumps(json_finite(payload), indent=2, allow_nan=False) + "\n")
    lines = [
        "# FPUT Evaluation — uploaded_warmup_v1",
        "",
        "| Model | Seeds | ICs/seed | Pairs | Events (gt/pred/both) | Rollout MSE | Energy Drift | Mode-1 RMSE | First Recurrence RelErr | Modal Spectrum L1 (first 4) | Eval time / seed (s) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary_rows:
        def cell(value, spec):
            if value is None or (isinstance(value, float) and not np.isfinite(value)):
                return "--"
            return f"{value:{spec}}"
        lines.append(
            f"| {row['model']} | {row['num_seeds']} | {row['ic_per_seed']} | {row['num_pairs']} | "
            f"{row['gt_events_detected']}/{row['pred_events_detected']}/{row['both_events_detected']} | "
            f"{cell(row['mse_seed_mean'], '.4e')} +/- {cell(row['mse_seed_std'], '.2e')} | "
            f"{cell(row['max_energy_drift_seed_mean'], '.4e')} +/- {cell(row['max_energy_drift_seed_std'], '.2e')} | "
            f"{cell(row['mode1_energy_rmse_seed_mean'], '.4e')} +/- {cell(row['mode1_energy_rmse_seed_std'], '.2e')} | "
            f"{cell(row['first_recurrence_rel_error_seed_mean'], '.4e')} +/- {cell(row['first_recurrence_rel_error_seed_std'], '.2e')} | "
            f"{cell(row['modal_spectrum_l1_seed_mean'], '.4e')} +/- {cell(row['modal_spectrum_l1_seed_std'], '.2e')} | "
            f"{cell(row['eval_seconds_seed_mean'], '.2f')} +/- {cell(row['eval_seconds_seed_std'], '.2f')} |"
        )
    lines.extend(["", "| Model | Valid paired time-error observations | Available time-error seeds | Invalid predictions |", "| :--- | ---: | ---: | ---: |"])
    for row in summary_rows:
        valid_pairs = sum(row["first_recurrence_rel_error_valid_count_by_seed"].values())
        lines.append(f"| {row['model']} | {valid_pairs} | {row['first_recurrence_rel_error_valid_seed_count']} | {row['invalid_prediction_count']} |")
    out_md.write_text("\n".join(lines) + "\n")
    return out_json, out_md

def plot_summary(summary_rows, output_stem):
    if not summary_rows:
        raise ValueError("No summary rows to plot")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    metrics = [("mse", "Rollout MSE"), ("max_energy_drift", "Energy drift"),
               ("mode1_energy_rmse", "Mode-1 energy RMSE"),
               ("first_recurrence_rel_error", "Uploaded warmup event-time error")]
    row_map = {row["model"]: row for row in summary_rows}
    order = [m for m in ("gscd", "hnn", "node", "gsympnet") if m in row_map]
    order += sorted(set(row_map) - set(order))
    plt.rcParams.update({"font.family": "serif", "font.size": 10})
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.6), constrained_layout=True)
    for ax, (metric, title) in zip(axes.ravel(), metrics):
        values, lower = [], []
        for x, model in enumerate(order):
            row = row_map[model]
            mean, std = row.get(metric + "_seed_mean"), row.get(metric + "_seed_std")
            if finite_number(mean):
                std = std if finite_number(std) else None
                ax.errorbar(x, mean, yerr=std, fmt="o", capsize=3, color=COLORS.get(model, "0.4"))
                values.append(mean)
                lower.append(mean - std if std is not None else mean)
            else:
                message = "N/A"
                if metric == "first_recurrence_rel_error":
                    message += f"\npaired={row.get('both_events_detected', 'unknown')}"
                ax.text(x, .08, message, transform=ax.get_xaxis_transform(), ha="center", fontsize=8)
        if not values:
            ax.set_ylim(0, 1)
            ax.set_yticks([])
        elif all(v == 0 for v in values) and all(v == 0 for v in lower):
            ax.set_ylim(-0.025, 0.1)
        elif min(values) > 0 and min(lower) > 0:
            ax.set_yscale("log")
        else:
            positive = [v for v in values if v > 0]
            ax.set_yscale("symlog", linthresh=min(positive)/10 if positive else 1e-4)
        ax.set_xlim(-.5, len(order)-.5)
        ax.set_xticks(range(len(order)), [MODEL_LABELS.get(m, m) for m in order], rotation=10)
        ax.set_title(title)
        ax.grid(axis="y", which="both", linestyle=":", alpha=.35)
    for suffix in ("pdf", "png"):
        out = FIG_DIR / f"{output_stem}.{suffix}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"Wrote {out}")
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["gscd", "node", "hnn"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--test_path", default="data/fput/test_recurrence.pt")
    parser.add_argument("--output_stem", default="fput_event_diagnostics")
    args = parser.parse_args()

    device = torch.device(args.device)
    bench = load_benchmark_module()
    test_path, trajectories = load_test_trajectories(args.test_path)
    missing = [checkpoint_path(model, seed) for model in args.models for seed in args.seeds if not checkpoint_path(model, seed).is_file()]
    if missing:
        raise FileNotFoundError("Requested checkpoints are missing: " + ", ".join(map(str, missing)))
    source_metadata = {"test_path": str(test_path), "test_data_sha256": file_sha256(test_path),
                       "shape": list(trajectories.shape), "dt": float(bench.SYSTEM_DT["fput"]),
                       "script_sha256": file_sha256(__file__), "models_requested": args.models,
                       "seeds_requested": args.seeds, "torch_version": torch.__version__, "numpy_version": np.__version__}

    raw_rows = []
    for model_name in args.models:
        for seed in args.seeds:
            ckpt = checkpoint_path(model_name, seed)
            model, ckpt_obj, resolved_model = build_model(bench, ckpt, trajectories.shape[-1], device)
            for ic_idx, traj in enumerate(trajectories):
                metric = evaluate_trajectory(bench, model, traj, device)
                metric.update({
                    "system": "fput",
                    "model": resolved_model,
                    "seed": seed,
                    "ic_index": ic_idx,
                    "checkpoint": str(ckpt),
                    "best_val_loss": ckpt_obj.get("val_loss"),
                    "test_data_sha256": source_metadata["test_data_sha256"],
                    "resolved_model_controls": model._evaluation_configuration,
                })
                raw_rows.append(metric)
                trec = metric["first_recurrence_rel_error"]
                trec_str = f"{trec:.4e}" if trec is not None else "null"
                print(
                    f"fput/{resolved_model}/seed_{seed}/ic_{ic_idx}: "
                    f"mse={metric['mse']:.4e}, drift={metric['max_energy_drift']:.4e}, "
                    f"mode1={metric['mode1_energy_rmse']:.4e}, "
                    f"trec={trec_str} (gt_event={metric['gt_recurrence_detected']}, "
                    f"pred_event={metric['pred_recurrence_detected']})"
                )

    summary = summarise(raw_rows)
    out_json, out_md = write_outputs(raw_rows, summary, args.output_stem, sys.argv, source_metadata)
    print(f"Wrote {out_json}")
    print(f"Wrote {out_md}")
    plot_summary(summary, args.output_stem)

if __name__ == "__main__":
    main()
