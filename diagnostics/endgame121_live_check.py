"""核验真实渐进显示与留出预测相符，以及已接近真实终局时的规则证据。"""
import json
import os
from threading import Event

import numpy as np
import torch
from curriculum121 import replay
from diagnostics.endgame121_confirm import DATA, DOC
from diagnostics.endgame121_evaluate import interval
from endgame121_proof import prove_moves
from wdl121_display import ModelPredictor


def main():
    torch.set_num_threads(1)
    expected=json.loads((DOC/'confirmation.json').read_text())['rows']
    predictor=ModelPredictor()
    os.environ.update(CC121_WDL_MAX_SIMS='256',CC121_WDL_TOP_K='5')
    cases=[]
    draws=[]
    refs=0
    exact=0
    for group in range(16):
        data=json.loads((DATA/f'组{group:02}.json').read_text())
        if not data['options']:
            continue
        g=replay(data['opening'])
        snapshots=[]
        predictor.stream_search(g.board,g.player,g.ply,g.repetitions,Event(),
                                lambda val,running: snapshots.append(val))
        for snap in snapshots:
            if snap['simulations'] not in (128,256):
                continue
            for row in (r for r in expected if r['group']==group):
                if row['forced']:
                    c=next((c for c in snap['candidates'] if c['path']==row['path']),None)
                    if not c or c.get('proven'):
                        continue
                    assert c.get('reference')
                    probs=c['wdl']
                else:
                    if snap.get('proven'):
                        continue
                    probs=snap['p1_wdl'][::1 if g.player==1 else -1]
                np.testing.assert_allclose(probs,row['corrected'],atol=1e-6)
                refs+=1
        # One unforced trajectory per eligible source. Check last three nonterminal states.
        trial=data['options'][-1]['trials'][0]
        for i,path in enumerate(trial['paths']):
            remaining=len(trial['paths'])-i
            if remaining<=3:
                proof=prove_moves(g.board,g.player,g.ply,g.repetitions)
                value=proof['root']
                if value is not None:
                    absolute=value if g.player==1 else -value
                    for d in range(1,proof['depth']+1):
                        if interval(g,d)==(absolute,absolute):
                            break
                    else:
                        raise AssertionError('独立全宽上下界不能确认根结果')
                    exact+=1
                cases.append(dict(group=group,ply=g.ply,remaining=remaining,side=g.player,
                                  value=value,legal=len(proof['values']),nodes=proof['nodes']))
            g.play(path)
        # Check the final action of every true drawn continuation separately.
        for arm in data['options']:
            for trial in arm['trials']:
                if trial['result'][0]!=0 or trial['result'][1]=='max_ply':
                    continue
                moves=([arm['path']] if arm['path'] else [])+trial['paths']
                pos=replay(data['opening']+moves[:-1])
                result=prove_moves(pos.board,pos.player,pos.ply,pos.repetitions)
                assert result['values'][tuple(moves[-1])]==0
                root=result['root']
                if root is not None:
                    target=root if pos.player==1 else -root
                    assert any(interval(pos,d)==(target,target) for d in range(1,result['depth']+1))
                pos.play(moves[-1])
                assert pos.result()==tuple(trial['result'])
                draws.append(dict(group=group,root=root,action=0,reason=pos.result()[1]))
    assert refs and exact
    (DOC/'live_check.json').write_text(json.dumps(dict(comparisons=refs,proven=exact,cases=cases,draws=draws),indent=2))
    print('核验显示概率',refs,'终局前已证',exact,'总局面',len(cases))


if __name__=='__main__':
    main()
