"""独立重放真实续弈；固定进度校准；用全宽区间搜索另行核验规则证明。"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import rules121 as rules
from curriculum121 import replay
from endgame121_proof import prove_moves, relevant
from wdl121_data import identity


from endgame121_calibration import adjust, features


def corrected(row, weights):
    return adjust(row['raw'],row['features'],weights)


def fit(rows):
    weights=np.zeros(3)
    for _ in range(20):
        gradient=weights.copy()
        hessian=np.eye(3)
        for row in rows:
            win,_,loss=row['raw']
            if win*loss==0:
                continue
            x=np.array(row['features'])
            c=corrected(row,weights)
            q=c[0]/(c[0]+c[2])
            w,_,l=row['counts']
            gradient+=((w+l)*q-w)*x
            hessian+=(w+l)*q*(1-q)*np.outer(x,x)
        weights-=np.linalg.solve(hessian,gradient)
    return weights


def scores(rows,key):
    errors=[]
    for row in rows:
        counts=np.array(row['counts'])
        if counts.sum():
            err=((np.eye(3)-row[key])**2).sum(axis=1)
            errors.append(np.dot(counts,err)/counts.sum())
    return float(np.mean(errors)) if errors else None


def interval(g, depth):
    # Independent oracle: absolute P1 score bounds, max for P1, min for P2.
    winner,reason=g.result()
    if reason=='max_ply':
        return -1,1
    if winner is not None:
        score={1:1,0:0,2:-1}[winner]
        return score,score
    if not depth:
        return -1,1
    result=(-1,-1) if g.player==1 else (1,1)
    for _,move in rules.get_all_moves(g.board,g.player):
        player=g.player
        g.play(move)
        bounds=interval(g,depth-1)
        g.undo()
        combine=max if player==1 else min
        result=tuple(map(combine,result,bounds))
        if result == ((1,1) if player==1 else (-1,-1)):
            break
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    rows=[]
    roots=[]
    used=set()
    for group in range(24):
        record=json.loads((args.directory/f'组{group:02}.json').read_text())
        if not record['options']:
            continue
        g=replay(record['opening'])
        assert g.player==record['player'] and identity(g) not in used
        used.add(identity(g))
        legal=rules.get_all_moves(g.board,g.player)
        proof=prove_moves(g.board,g.player,g.ply,g.repetitions) if relevant(g.board,legal) else None
        verified=0
        if proof:
            for path,value in proof['values'].items():
                if value is None:
                    continue
                side=g.player
                g.play(path)
                target=value if side==1 else -value
                # Most late outcomes resolve within two plies. Escalate only on demand.
                for depth in range(proof['depth']):
                    if interval(g,depth)==(target,target):
                        break
                else:
                    raise AssertionError('规则证明与独立上下界不符')
                g.undo()
                verified+=1
        roots.append(dict(group=group,legal=len(legal),proven=verified,
                          root=None if proof is None else proof['root']))
        for opt in record['options']:
            side=g.player
            g.play(opt['path'])
            assert identity(g) not in used
            used.add(identity(g))
            counts=[0,0,0]
            truncated=0
            for trial in opt['trials']:
                for path in trial['paths']:
                    g.play(path)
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
            rows.append(dict(group=group,side=side,raw=opt['wdl'],features=features(g.board,side),
                             counts=counts,truncated=truncated,win_interval=[center-half,center+half]))
            g.undo()
    weights=fit([r for r in rows if r['group']<12])
    dev=[r for r in rows if r['group']>=12]
    for row in rows:
        row['corrected']=corrected(row,weights)
    partitions={'全部':dev,'中盘':[r for r in dev if not r['group']%2],
                '残局':[r for r in dev if r['group']%2]}
    partitions.update({f'P{s}':[r for r in dev if r['side']==s] for s in (1,2)})
    stats={k:[scores(v,'raw'),scores(v,'corrected')] for k,v in partitions.items()}
    ranked=[]
    for a,b in zip(dev[::2],dev[1::2]):
        def points(row):
            w,d,l=row['counts']
            return (w+.5*d)/(w+d+l) if w+d+l else None
        pa,pb=points(a),points(b)
        if pa is None or pb is None or abs(pa-pb)<.25:
            continue
        ranked.append([int((pa-pb)*(np.dot(a[k],[1,.5,0])-np.dot(b[k],[1,.5,0]))>0) for k in ('raw','corrected')])
    result=dict(weights=weights.tolist(),roots=roots,rows=rows,development_brier=stats,
                rankings=ranked,gate=all(a is not None and b<a for a,b in stats.values()))
    path=Path('docs/experiments/endgame121_20261204/result.json')
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(stats,result['gate'],flush=True)


if __name__=='__main__':
    main()
