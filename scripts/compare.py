from pathlib import Path
import sys, time, argparse, json, platform, csv, hashlib
import numpy as np
import torch
from collections import defaultdict

parser = argparse.ArgumentParser()
parser.add_argument('--repo', type=Path, required=True)
parser.add_argument('--artifacts', type=Path)
parser.add_argument('--corrections', default=4, type=int)
parser.add_argument('--repeats', default=3, type=int)
parser.add_argument('--out', default=Path('comparison'), type=Path)
args = parser.parse_args()
assert args.repeats >= 1
out=args.out
out.mkdir(exist_ok=True, parents=True)
ar = args.artifacts or args.repo
sys.path[:0]=[str(args.repo.resolve()/'src'),str(args.repo.resolve()/'scripts')]
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
from run_final_benchmarks import build_model, state_difference, SYSTEM_DT
from evaluate_spherical_pendulum_meridian import evaluate_pair
from model import rk4_step

def read(p):
    return torch.load(ar/p, map_location='cpu', weights_only=True)

def model(payload, variant, dim):
    a=payload['args']
    net=build_model(variant,dim,hidden=a['hidden'],sparsity=a['sparsity'],
                    separable=not a['non_separable'],implicit_max_iters=args.corrections,implicit_tol=1e-6)
    net.load_state_dict(payload['model_state'],strict=True)
    return net.eval().requires_grad_(False)

def prepare(net, method, dt):
    L=net.linear_part.L
    if method=='gscd_nosplit':
        def f(x):
            return x @ L.T + net.nonlin_part.vector_field(x)
        return lambda u: rk4_step(f,u,dt)
    if method=='gscd':
        eye=torch.eye(L.shape[0],dtype=L.dtype)
        half=torch.linalg.solve(eye-(dt/4)*L,eye+(dt/4)*L)
    elif method=='gscd_exp':
        half=torch.matrix_exp((dt/2)*L)
    else:
        raise ValueError(method)
    return lambda u: net.nonlin_part(u @ half.T,dt) @ half.T

def simulate(step,x,n):
    traj=[x]
    for _ in range(n):
        traj.append(step(traj[-1]))
    return torch.stack(traj,dim=1)

def scores(sysname,gt,pred):
    d=state_difference(sysname,pred,gt)
    row={'mse':np.mean(d**2)}
    if sysname=='toda':
        q,p=np.split(pred,2,axis=2)
        E=0.5*(p**2).sum(axis=2)+np.exp(q-np.roll(q,-1,axis=2)).sum(axis=2)
        row['drift']=np.abs((E-E[:,0:1])/E[:,0:1]).max(axis=1).mean()
    else:
        pairs=[evaluate_pair(g,p,0.05) for g,p in zip(gt,pred)]
        for key in ['section_cloud_rmse','return_map_cloud_rmse','max_p_phi_drift']:
            vals=np.array([pair[key] for pair in pairs])
            row[key]=np.nanmean(vals)
            row['n_'+key]=int(np.isfinite(vals).sum())
    return row

def write_csv(name,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)
cpu=platform.processor()
if Path('/proc/cpuinfo').exists():
    cpu=next((line.split(':')[-1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),cpu)
meta={'cpu':cpu,'torch':torch.__version__,'numpy':np.__version__,'python':platform.python_version(),'threads':1,'post_predictor_corrections':args.corrections,
      'repeats':args.repeats,'precision':'float64','warmup_steps':25,
      'timed':'Full test batch, all steps and trajectory stacking, cached operator. Excludes loading, construction, metrics and I/O. Rotated order. CPU thread seconds.',
      'setup':'median of 5 blocks of 100 builds, microseconds per construction, includes L from R',
      'sha256':{}}
torch.manual_seed(0)
rows=[]
with torch.no_grad():
    for system,source,methods in [('toda','gscd',['gscd','gscd_exp']),
                                  ('spherical_pendulum','gscd',['gscd','gscd_exp','gscd_nosplit']),
                                  ('spherical_pendulum','gscd_nosplit',['gscd','gscd_exp','gscd_nosplit'])]:
        data=read('data/'+system+'/test.pt')
        assert data.dtype==torch.float64
        x=data[:,0].contiguous()
        dt=SYSTEM_DT[system]
        for seed in range(5):
            path=f'checkpoints/{system}/{source}/multiseed/seed_{seed}/best.pt'
            meta['sha256'][path]=hashlib.sha256((ar/path).read_bytes()).hexdigest()
            payload=read(path)
            assert payload['args']['model']==source
            steps,build,results,times={},{},{},defaultdict(list)
            for method in methods:
                net=model(payload,method,x.shape[1])
                step=prepare(net,method,dt)
                torch.testing.assert_close(step(x),net.step(x,dt),atol=1e-12,rtol=1e-12)
                simulate(step,x,25)
                steps[method]=step
                builds=[]
                for _ in range(5):
                    t=time.thread_time()
                    for __ in range(100):
                        prepare(net,method,dt)
                    builds.append((time.thread_time()-t)*1e4)
                build[method]=np.median(builds)
            for r in range(args.repeats):
                n=(seed+r)%len(methods)
                for method in methods[n:]+methods[:n]:
                    t=time.thread_time()
                    pred=simulate(steps[method],x,data.shape[1]-1)
                    elapsed=time.thread_time()-t
                    times[method].append(elapsed)
                    if r==0:
                        assert torch.isfinite(pred).all()
                        results[method]=scores(system,data.numpy(),pred.numpy())
            for method in methods:
                row=dict(system=system,weights=source,seed=seed,integrator=method,dt=dt,n_ic=len(data),steps=data.shape[1]-1,
                         setup_us=build[method],rollout_s=np.median(times[method]),**results[method])
                for j,t in enumerate(times[method]):
                    row[f'rep{j+1}_s']=t
                rows.append(row)
                print(system,source,seed,method,'MSE',row['mse'],'sec',row['rollout_s'],flush=True)
            write_csv('per_seed.csv',rows)
summary=[]
for key in dict.fromkeys((r['system'],r['weights'],r['integrator']) for r in rows):
    items=[r for r in rows if (r['system'],r['weights'],r['integrator'])==key]
    obj=dict(zip(('system','weights','integrator'),key))
    for metric in ['mse','drift','section_cloud_rmse','return_map_cloud_rmse','max_p_phi_drift','setup_us','rollout_s']:
        if metric in items[0]:
            x=[r[metric] for r in items]
            obj[metric+'_mean']=np.mean(x)
            obj[metric+'_sd']=np.std(x,ddof=1)
    summary.append(obj)
write_csv('summary.csv',summary)
(out/'environment.json').write_text(json.dumps(meta,indent=2))
