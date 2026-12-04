"""逐手重放确认组。每个根等权，分别检查未强制走法和固定候选。"""
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from curriculum121 import replay
from diagnostics.endgame121_evaluate import scores
from endgame121_calibration import adjust, features
from wdl121_data import identity

DOC=Path('docs/experiments/endgame121_20261204')
DATA=Path('nn_checkpoints/experiments/endgame121_20261204_confirm')


def main():
    rows=[]
    used=set()
    for group in range(16):
        rec=json.loads((DATA/f'组{group:02}.json').read_text())
        g=replay(rec['opening'])
        if not rec['options']:
            continue
        assert g.player==(1 if group%4<2 else 2)
        assert identity(g) not in used
        used.add(identity(g))
        side=g.player
        for arm in rec['options']:
            forced=arm['path'] is not None
            if forced:
                g.play(arm['path'])
                assert identity(g) not in used
                used.add(identity(g))
            counts=[0,0,0]
            truncated=0
            for trial in arm['trials']:
                for step in trial['paths']:
                    g.play(step)
                winner,reason=g.result()
                assert [winner,reason]==trial['result'] and winner is not None
                if reason=='max_ply':
                    truncated+=1
                else:
                    counts[1 if winner==0 else 0 if winner==side else 2]+=1
                for _ in trial['paths']:
                    g.undo()
            n=sum(counts)
            q=counts[0]/n if n else 0
            z=1.96
            center=(q+z*z/(2*n))/(1+z*z/n) if n else .5
            half=z*math.sqrt(q*(1-q)/n+z*z/(4*n*n))/(1+z*z/n) if n else .5
            rows.append(dict(win_interval=[center-half,center+half],group=group,side=side,forced=forced,path=arm['path'],raw=arm['wdl'],
                             corrected=adjust(arm['wdl'],features(g.board,side)),counts=counts,truncated=truncated))
            if forced:
                g.undo()
    report={}
    for name,forced in [('候选',True),('原根',False)]:
        part=[r for r in rows if r['forced']==forced]
        parts={'全体':part,'中盘':[r for r in part if not r['group']%2],'残局':[r for r in part if r['group']%2],
               'P1':[r for r in part if r['side']==1],'P2':[r for r in part if r['side']==2]}
        metrics={k:[scores(v,'raw'),scores(v,'corrected')] for k,v in parts.items()}
        coverage=Counter(r['group']%4 for r in part if sum(r['counts']))
        enough=all(coverage[i]>=(4 if forced else 2) for i in range(4))
        report[name]=dict(metrics=metrics,gate=enough and all(a is not None and b<a for a,b in metrics.values()))
    ranked=[]
    for group in range(16):
        opts=[r for r in rows if r['group']==group and r['forced']]
        if len(opts)!=2 or min(sum(r['counts']) for r in opts)<7:
            continue
        gap=np.diff([np.dot(r['counts'],[1,.5,0])/sum(r['counts']) for r in opts])[0]
        if abs(gap)>=.25:
            ranked.append([int(gap*np.diff([np.dot(r[key],[1,.5,0]) for r in opts])[0]>0) for key in ('raw','corrected')])
    print(report)
    (DOC/'confirmation.json').write_text(json.dumps(dict(results=report,rankings=ranked,rows=rows),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
