from argparse import ArgumentParser
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from matplotlib.lines import Line2D
import numpy as np

MODELS = {'gscd':'GSC-HNN','gscd_nosplit':'GSC-no-split','gsympnet':'G-SympNet',
          'hnn':'HNN','hnn_implicit':'HNN-Implicit','hnn_symp':'HNN-sep-symp','node':'NODE'}
FIELDS = {'mse':'Rollout MSE', 'section_cloud_rmse':'Section RMSE',
          'return_map_cloud_rmse':'Return RMSE', 'max_p_phi_drift':r'$p_\phi$ drift'}
FIGURE_DIR = Path(__file__).resolve().parents[1] / 'results' / 'figures' / 'spherical_pendulum'


def aggregate(path):
    with path.open(encoding='utf8',newline='') as stream:
        raw = list(csv.DictReader(stream))
    results = []
    for field in FIELDS:
        for model, label in MODELS.items():
            seeds, counts = [], []
            for seed in range(5):
                subset = [r for r in raw if r['model'] == model and int(r['seed']) == seed]
                assert sorted(int(r['ic']) for r in subset)==list(range(20)), (model,seed)
                values = np.array([float(r[field]) for r in subset])
                selected = values[~np.isnan(values)]
                if not len(selected) or not np.all(np.isfinite(selected)):
                    raise ValueError((model,field,seed))
                seeds.append(float(selected.mean()))
                counts.append(len(selected))
            mean = float(np.mean(seeds))
            sd = float(np.std(seeds,ddof=1))
            if model=='gscd':
                baseline = mean
            results.append(dict(model=label,checkpoint_model=model,metric=field,
                            mean=mean,sample_sd=sd,reference_mean=baseline,
                            normalized_mean=mean/baseline,normalized_sd=sd/baseline,
                            eligible_rollouts=sum(counts),
                            **{f'n_seed_{i}':v for i,v in enumerate(counts)},
                            **{f'mean_seed_{i}':v for i,v in enumerate(seeds)}))
    return results


def draw(rows,out):
    labels = list(MODELS.values())
    rows = {(r['metric'],r['model']):r for r in rows}
    plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix',
                         'pdf.fonttype':42,'ps.fonttype':42,'axes.unicode_minus':False,
                         'font.size':8.4,'xtick.labelsize':7.5,'ytick.labelsize':8.4,
                         'text.color':'#142331','axes.edgecolor':'#6f7e86'})
    fig=plt.figure(figsize=(6.84,2.44),facecolor='white')
    left, pitch, graphw = .135, .217, .128
    y0, height = .215, .657
    gray = '#405362'
    navy = '#124f78'
    for i,(key,title) in enumerate(FIELDS.items()):
        x0=left+pitch*i
        ax=fig.add_axes([x0,y0,graphw,height])
        ax.set_xscale('log',base=2)
        ax.set_xlim(.105,6.2)
        ax.set_ylim(len(labels)-.5,-.5)
        ax.set_xticks([.25,1,4],['0.25','1','4'])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_yticks(np.arange(len(labels)),labels if i==0 else ['']*len(labels))
        for spine in ['right','top','left']:
            ax.spines[spine].set_visible(False)
        ax.spines['bottom'].set_linewidth(.5)
        ax.tick_params(axis='y',length=0,pad=5,colors='#1b2b37')
        ax.tick_params(axis='x',length=2,pad=2,width=.5,colors=gray)
        for t in [.25,4]:
            ax.axvline(t,color='#e5e9ea',linewidth=.5,zorder=0)
        ax.axvline(1,color='#818e97',linewidth=.65,linestyle=(0,(2,2)),zorder=1)
        fig.text(x0+.096,.937,title,ha='center',va='center',fontsize=9.1,fontweight='bold')
        best=min(labels,key=lambda name: float(rows[key,name]['mean']))
        for j,label in enumerate(labels):
            r=rows[key,label]
            mu,sd=float(r['normalized_mean']),float(r['normalized_sd'])
            if not (ax.get_xlim()[0] < mu-sd <= mu+sd < ax.get_xlim()[1]):
                raise ValueError(f"Unplottable uncertainty for {key} and {label}")
            winner=label==best
            col=navy if winner else gray
            ax.errorbar(mu,j,xerr=sd,fmt='o',markersize=3.35,mfc=col if winner else 'white',
                        mec=col,mew=.75,ecolor=col,elinewidth=.8,capsize=1.65,zorder=3)
            ax.text(1.515,j,f"{float(r['mean']):.4f}",ha='right',va='center',
                    transform=ax.get_yaxis_transform(),color=navy if winner else '#263946',
                    fontsize=8.05,fontweight='bold' if winner else 'normal')
        if i>0:
            fig.add_artist(Line2D([x0-.011]*2,[y0,.957],transform=fig.transFigure,
                                  linewidth=.4,color='#d8dee1'))
    fig.add_artist(Line2D([.01,.985],[.887,.887],transform=fig.transFigure,
                          linewidth=.5,color='#83939e'))
    fig.text(left-.012,.937,"Model",ha='right',va='center',fontsize=9.1,fontweight='bold')
    fig.text(.557,.044,"Points and bars show ratios to GSC-HNN. Numbers give unscaled means.",
             ha='center',va='center',color=gray,fontsize=8)
    fig.savefig(out/'figure4.pdf',metadata={'Title':'Spherical pendulum errors over five training seeds'})
    fig.savefig(out/'figure4.png',dpi=420)
    plt.close(fig)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--rollouts',type=Path)
    parser.add_argument('--out',type=Path,default=FIGURE_DIR)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.rollouts is not None:
        entries=aggregate(args.rollouts)
        with (args.out/'figure4_values.csv').open('w',encoding='utf8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(entries[0]))
            writer.writeheader()
            writer.writerows(entries)
    else:
        with (FIGURE_DIR/'figure4_values.csv').open(encoding='utf8',newline='') as stream:
            entries=list(csv.DictReader(stream))
    draw(entries,args.out)
