import argparse
import csv
import json
import os
import sys
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["MPLBACKEND"] = "Agg"
sys.dont_write_bytecode = True
import numpy as np
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
SYSTEM = "spherical_pendulum"
MODELS = ("gscd", "hnn_implicit", "hnn", "node", "gscd_nosplit", "hnn_symp", "gsympnet")
METRICS = ("mse", "section_cloud_rmse", "return_map_cloud_rmse", "max_p_phi_drift")
ENERGIES = ("unclipped", "safe_sin", "abs_clip")


def save_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def diagnostic(path):
    theta, _, p_theta, p_phi = path.T
    sine = np.sin(theta)
    outside = (theta <= 0) | (theta >= np.pi)
    result = dict(theta_min=float(theta.min()), theta_max=float(theta.max()),
                  min_abs_sin=float(np.min(np.abs(sine))),
                  outside_states=int(outside.sum()), below_zero_states=int((theta <= 0).sum()),
                  above_pi_states=int((theta >= np.pi).sum()), safe_sin_clips=int((sine < 1e-8).sum()),
                  abs_clips=int((np.abs(sine) < 1e-8).sum()),
                  first_outside_index=int(np.argmax(outside)) if outside.any() else -1)
    for key, den in zip(ENERGIES, (sine, np.maximum(sine, 1e-8), np.maximum(np.abs(sine), 1e-8))):
        with np.errstate(divide="ignore",invalid="ignore"):
            H = .5 * (p_theta**2 + p_phi**2 / den**2) + (1 - np.cos(theta))
        result["H0"] = float(H[0])
        result["max_rel_" + key] = float(np.max(np.abs(H - H[0])) / abs(H[0]))
    return result


def forecast(module, ckpt_path, model_name, states, dt, nsteps, corrections):
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    args = checkpoint["args"]
    assert args["model"] == model_name
    model = module.build_model(
        model_name, states.shape[-1], hidden=args.get("hidden",128), sparsity=args.get("sparsity","dense"),
        separable=module.infer_separable(checkpoint,states.shape[-1]),
        implicit_max_iters=corrections if corrections is not None else args.get("implicit_max_iters",5), implicit_tol=args.get("implicit_tol",1e-6))
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    u = states.clone()
    if hasattr(model, "prepare_initial_state"):
        u = model.prepare_initial_state(u)
    pred = [u.detach().clone()]
    with torch.no_grad():
        for _ in range(nsteps):
            u = model.step(u,dt).detach()
            pred.append(u.clone())
    values = torch.stack(pred,dim=1).numpy()
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite predictions for {ckpt_path}")
    return values


def summarize(model, rows):
    rec = dict(model=model, n_rollouts=len(rows),
               outside_rollouts=sum(r["outside_states"]>0 for r in rows),
               outside_states=sum(r["outside_states"] for r in rows),
               below_zero_states=sum(r["below_zero_states"] for r in rows),
               above_pi_states=sum(r["above_pi_states"] for r in rows),
               safe_sin_clips=sum(r["safe_sin_clips"] for r in rows),
               abs_clips=sum(r["abs_clips"] for r in rows),
               theta_min=min(r["theta_min"] for r in rows),
               theta_max=max(r["theta_max"] for r in rows),
               min_abs_sin=min(r["min_abs_sin"] for r in rows))
    for field in (*METRICS,*("max_rel_"+k for k in ENERGIES)):
        means = []
        for seed in sorted(set(r["seed"] for r in rows)):
            subset = [r[field] for r in rows if r["seed"] == seed and not np.isnan(r[field])]
            if subset:
                means.append(np.mean(subset))
        rec[field+"_n"] = sum(not np.isnan(r[field]) for r in rows)
        rec[field+"_mean"] = float(np.mean(means)) if means else np.nan
        rec[field+"_sd"] = float(np.std(means,ddof=1)) if len(means)>1 else np.nan
    return rec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--artifacts', type=Path)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--corrections', type=int)
    parser.add_argument('--models', choices=MODELS,nargs='+',default=MODELS)
    args = parser.parse_args()
    if args.corrections is not None and args.corrections < 1:
        parser.error('At least one midpoint correction is needed.')
    repo,artifacts,out = args.repo.resolve(),(args.artifacts or args.repo).resolve(),args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    sys.path[:0] = [str(repo/'scripts'), str(repo/'src')]
    import run_final_benchmarks as bench
    import evaluate_spherical_pendulum_meridian as meridian
    dt = bench.SYSTEM_DT[SYSTEM]
    data = torch.load(artifacts/'data'/SYSTEM/'test.pt',map_location="cpu",weights_only=True).to(torch.float64)
    assert data.shape == (20,1001,4) and dt == .05
    baseline = [dict(ic=i, **diagnostic(path)) for i,path in enumerate(data.numpy())]
    save_csv(out/'reference.csv',baseline)
    print('H0 min/max',min(r['H0'] for r in baseline), max(r['H0'] for r in baseline), 'max reference drift', max(r['max_rel_unclipped'] for r in baseline),flush=True)
    published={}
    raw={}
    for name in ('spherical_pendulum_meridian_5seed.json','gsympnet_spherical_pendulum_meridian_5seed.json'):
        source = repo/'results'/name
        if source.is_file():
            saved = json.loads(source.read_text())
            for rec in saved['raw']:
                raw[(rec["model"],rec["seed"],rec["ic_index"])] = rec
            for rec in saved["summary"]:
                published[rec["model"]] = rec
    details,overall,by_seed,comparison = [],[],[],[]
    for model in args.models:
        for seed in range(5):
            ckpt = artifacts/'checkpoints'/SYSTEM/model/'multiseed'/f'seed_{seed}'/'best.pt'
            predict = forecast(bench, ckpt, model, data[:,0],dt,data.size(1)-1,args.corrections)
            rows = []
            for i, (ref,path) in enumerate(zip(data.numpy(), predict)):
                metrics = meridian.evaluate_pair(ref, path, dt)
                row = dict(model=model, seed=seed,ic=i,**diagnostic(path))
                np.testing.assert_allclose(row["max_rel_safe_sin"],metrics["max_energy_drift"],rtol=1e-12)
                row.update({f:metrics[f] for f in (*METRICS,"num_section_crossings")})
                rows.append(row)
            details.extend(rows)
            by_seed.append(dict(seed=seed,**summarize(model,rows)))
            print(model,seed,by_seed[-1]["outside_rollouts"],flush=True)
        summary = summarize(model, [r for r in details if r['model']==model])
        overall.append(summary)
        if model in published:
            for key in (*METRICS, "max_rel_safe_sin"):
                source_key = "max_energy_drift" if key=="max_rel_safe_sin" else key
                old = published[model][source_key+"_seed_mean"]
                obs = summary[key+"_mean"]
                deltas = [abs(r[key]-raw[model,r['seed'],r['ic']][source_key]) for r in details if r['model']==model]
                comparison.append(dict(model=model,metric=key,published=old,reproduced=obs,difference=obs-old,
                                       max_abs_diff_per_rollout=np.nanmax(deltas)))
        print(summary,flush=True)
        for stem,entries in (("rollouts",details),("summary",overall),("by_seed",by_seed),("comparison",comparison)):
            if entries:
                save_csv(out/(stem+".csv"),entries)

if __name__ == "__main__":
    main()
