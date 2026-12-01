"""Plot completed ratio-sensitivity results; no embedded or fabricated numbers."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite',choices=('clean-ratio','poison-rate'),required=True)
    p.add_argument('--tag',default='paper_v1')
    args=p.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=ROOT/'analysis/output/paper'/args.tag/args.suite
    rows=json.loads((output/'results.json').read_text())
    if not rows or any(r['status']!='complete' for r in rows):raise ValueError('Report all planned runs before plotting')
    groups=defaultdict(list)
    for r in rows:groups[r['dataset']].append(r)
    xkey='ratio' if args.suite=='clean-ratio' else 'pratio'
    for dataset,group in groups.items():
        fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
        for ax,metric in zip(axes,('ACC_pct','ASR_pct')):
            for attack in dict.fromkeys(r['attack'] for r in group):
                selected=sorted((r for r in group if r['attack']==attack),key=lambda r:r[xkey])
                ax.plot([100*r[xkey] for r in selected],[r[metric] for r in selected],marker='o',label=attack)
            ax.set_xlabel('Trusted clean training data (%)' if xkey=='ratio' else 'Poisoning rate (%)')
            ax.set_ylabel(metric.replace('_pct',' (%)'));ax.grid(alpha=.2)
        axes[-1].legend(fontsize=7)
        fig.savefig(output/(dataset+'.pdf'));fig.savefig(output/(dataset+'.png'),dpi=200);plt.close(fig)
        print(output/(dataset+'.pdf'))


if __name__=='__main__':main()
