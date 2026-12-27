import torch, csv, sys, json, argparse
import numpy as np
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--repo',type=Path,required=True)
p.add_argument('--artifacts',type=Path)
p.add_argument('--per-ic', action='store_true')
p.add_argument('--caps', type=int, nargs='+', default=[4,5])
p.add_argument('--out',type=Path,default=Path('double_check.csv'))
a=p.parse_args()
ar=a.artifacts or a.repo
sys.path[:0]=[str(a.repo.resolve()/'src'),str(a.repo.resolve()/'scripts')]
from run_final_benchmarks import build_model, state_difference
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
d=torch.load(ar/'data/double_pendulum/test.pt',map_location='cpu',weights_only=True)
data=json.loads((a.repo/'results/multi_ic_pendula_wrapped_5seed.json').read_text())['raw']
rows=[]
with torch.no_grad():
 for kind in ['gscd','hnn_implicit']:
    for seed in range(5):
        path=ar/f'checkpoints/double_pendulum/{kind}/multiseed/seed_{seed}/best.pt'
        payload=torch.load(path,map_location='cpu',weights_only=True)
        released=np.array([r['mse'] for r in sorted(data,key=lambda x:x['ic_index']) if r['system']=='double_pendulum' and r['model']==kind and r['seed']==seed])
        for m in a.caps:
            net=build_model(kind,4,separable=False,implicit_max_iters=m,implicit_tol=1e-6)
            net.load_state_dict(payload['model_state'],strict=True)
            net.eval()
            outputs=[]
            for batch in d.split(1 if a.per_ic else len(d)):
                u=batch[:,0].clone()
                result=[u]
                for j in range(1000):
                    u=net.step(u,0.05)
                    result.append(u)
                outputs.append(torch.stack(result,dim=1))
            pred=torch.cat(outputs,dim=0)
            mse=state_difference('double_pendulum',pred,d).square().mean((1,2)).numpy()
            for i,val in enumerate(mse):
                rows.append([kind,seed,i,m,released[i],val,abs(val-released[i])])
            print(kind,seed,m, np.mean(mse), np.mean(released),np.max(np.abs(mse-released)),sum(np.abs(mse-released)<1e-5),flush=True)
        with a.out.open('w',newline='') as of:
            w=csv.writer(of)
            w.writerow(['model','seed','ic','corrections','archive','observed','abs_diff'])
            w.writerows(rows)
