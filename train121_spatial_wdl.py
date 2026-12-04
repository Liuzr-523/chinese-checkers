"""在新自弈上训练位置敏感的胜和负残差，并与当前显示估计对照。"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
import rules121 as rules
from az121 import encode, search
from checkpoint121_save import digest
from curriculum121 import replay
from diagnostics.endgame121_candidates import play
from endgame121_calibration import PARENT_SHA, adjust, features
from wdl121 import WDLNet121, terminal_class
from wdl121_data import identity, make_schedule

ROOT=Path('nn_checkpoints/experiments')
OUT=ROOT/'spatial121_wdl_r1'
DOC=Path('docs/experiments/spatial121_wdl_r1')
PARENT=ROOT/'wdl121_loop_20261107_run2/candidate_step2000.pt'
SEED=1204701


def write(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2))


def exclude_history():
    old=ROOT/'wdl121_head_only_20261107'
    blocked=set(json.loads((old/'history_exclusions.json').read_text())['orbits'])
    def add(paths):
        game=rules.Game()
        for path in paths:
            game.play(path)
            blocked.add(identity(game))
    for file in (old/'games.jsonl',old/'probe_games.jsonl'):
        for line in file.read_text().splitlines():
            rec=json.loads(line)
            add(rec['opening']+rec['paths'])
    for folder in ROOT.glob('endgame121_20261204*'):
        for row in json.loads((folder/'开局.json').read_text()):
            add(row['opening'])
        for file in folder.glob('组*.json'):
            rec=json.loads(file.read_text())
            add(rec['opening'])
            for arm in rec['options']:
                prefix=rec['opening']+([arm['path']] if arm['path'] else [])
                for trial in arm['trials']:
                    add(prefix+trial['paths'])
    for file in Path('logs/expert_web_games').glob('*.json'):
        game=rules.Game()
        for event in json.loads(file.read_text())['moves']:
            if event.get('event')=='undo':
                for _ in range(event['undone_plies']):
                    game.undo()
            else:
                game.play(event['path'])
            blocked.add(identity(game))
    return blocked


def samples(games,blocked,model):
    rows=[]
    with torch.no_grad():
        for group,record in enumerate(games):
            g=replay(record['opening'])
            winner,reason=record['result']
            for remaining,path in zip(range(len(record['paths']),0,-1),record['paths']):
                label=terminal_class(winner,g.player,reason)
                oid=identity(g)
                if label is not None and oid not in blocked:
                    x=encode(g.board,g.player,g.ply,g.repetitions,canonical=model.canonical)
                    late_root=g.ply>=35 and max(sum(g.board[i]==s for i in rules.GOAL[s]) for s in (1,2))>=9
                    rows.append(dict(group=group,oid=oid,x=x,label=label,remaining=remaining,
                                     player=g.player,ply=g.ply,late_root=late_root))
                g.play(path)
            assert tuple(g.result())==tuple(record['result'])
    train={r['oid'] for r in rows if r['group']<64}
    dev={r['oid'] for r in rows if r['group']>=64}
    cross=train & dev
    return [r for r in rows if r['oid'] not in cross],len(cross)


def main():
    assert digest(PARENT)==PARENT_SHA
    parser=argparse.ArgumentParser()
    parser.add_argument('--use-collected',action='store_true')
    resume=parser.parse_args().use_collected
    if resume:
        if (OUT/'candidate.pt').exists() or (OUT/'result.json').exists():
            raise ValueError('该轮已有训练产物')
    else:
        OUT.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    model=WDLNet121.load(PARENT).requires_grad_(False)
    blocked=exclude_history()
    schedule=make_schedule(model,blocked,count=96,train=64,development=32,seed=SEED)
    if resume:
        assert schedule==json.loads((OUT/'开局.json').read_text())
        games=[json.loads(line) for line in (OUT/'对局.jsonl').read_text().splitlines()]
        assert len(games)==len(schedule)
        assert all(g['opening']==r['opening'] for g,r in zip(games,schedule))
    else:
        write(OUT/'开局.json',schedule)
        games=[]
        with (OUT/'对局.jsonl').open('x') as archive:
            for row in schedule:
                g=replay(row['opening'])
                paths=play(model,g,SEED+1000+row['group'])
                record=dict(opening=row['opening'],paths=paths,result=g.result())
                archive.write(json.dumps(record)+'\n')
                archive.flush()
                games.append(record)
                if len(games)%16==0:
                    print('采集完成',len(games),flush=True)
    rows,cross=samples(games,blocked,model)
    cached=[]
    baseline=[]
    with torch.no_grad():
        for offset in range(0,len(rows),64):
            x=torch.from_numpy(np.stack([r['x'] for r in rows[offset:offset+64]]))
            h=model.stem(x).relu()
            for block in model.blocks:
                h=(h+block(h)).relu()
            cells=h[:,:,model.rows,model.cols].transpose(1,2)
            cached.append(cells.flatten(1))
            baseline.append(model.wdl(cells.mean(1)))
    cells=torch.cat(cached)
    logits=torch.cat(baseline)
    labels=torch.tensor([r['label'] for r in rows])
    groups=np.array([r['group'] for r in rows])
    late=np.array([r['remaining']<=16 for r in rows])
    pools=[[np.flatnonzero((groups==g)&mask) for g in range(64)] for mask in (np.ones(len(rows),bool),late)]
    pools=[[a for a in pool if len(a)] for pool in pools]
    model.metadata.update(spatial_wdl=True,parent_sha256=PARENT_SHA)
    model.spatial_wdl=nn.Linear(cells.shape[1],3,bias=False)
    nn.init.zeros_(model.spatial_wdl.weight)
    opt=torch.optim.AdamW(model.spatial_wdl.parameters(),lr=.0003)
    for _ in range(600):
        idx=[rng.choice(pool[rng.integers(len(pool))]) for pool in pools for _ in range(16)]
        loss=nn.functional.cross_entropy(logits[idx]+model.spatial_wdl(cells[idx]),labels[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    checkpoint=OUT/'candidate.pt'
    model.save(checkpoint)
    candidate=WDLNet121.load(checkpoint).requires_grad_(False)
    parent=WDLNet121.load(PARENT).requires_grad_(False)
    for key,val in parent.state_dict().items():
        assert torch.equal(val,candidate.state_dict()[key])
    stats={}
    probes=[]
    with torch.no_grad():
        dev=np.flatnonzero(groups>=64)
        probs=[]
        for batch in np.array_split(dev,max(1,len(dev)//64)):
            x=torch.from_numpy(np.stack([rows[i]['x'] for i in batch]))
            policy,wdl=candidate.forward_wdl(x)
            old_policy,old_wdl=parent.forward_wdl(x)
            assert torch.equal(policy,old_policy)
            torch.testing.assert_close(wdl,logits[batch]+model.spatial_wdl(cells[batch]),atol=1e-5,rtol=1e-5)
            probs.extend(torch.stack([old_wdl.softmax(-1),wdl.softmax(-1)],dim=1).tolist())
        errors=((np.array(probs)-np.eye(3)[labels[dev].numpy()][:,None,:])**2).sum(axis=2)
        sides=np.array([rows[i]['player'] for i in dev])
        for name,mask in [('全程',groups[dev]>=64),('末段',late[dev]),('末段P1',late[dev]&(sides==1)),('末段P2',late[dev]&(sides==2))]:
            stats[name]=np.mean([errors[mask&(groups[dev]==g)].mean(axis=0) for g in np.unique(groups[dev][mask])],axis=0).tolist()
        for group in np.unique(groups[dev]):
            row=next((rows[i] for i in dev if groups[i]==group and rows[i]['late_root']),None)
            if row is None:
                continue
            record=games[group]
            g=replay((record['opening']+record['paths'])[:row['ply']])
            assert identity(g)==row['oid']
            pred=[]
            for net in (parent,candidate):
                _,info=search(net,g.board,g.player,g.ply,g.repetitions,simulations=128,wdl_stats=True)
                prob=info['root_wdl']
                pred.append(adjust(prob,features(g.board,g.player)) if net is parent else prob)
            probes.append(dict(group=int(group),label=row['label'],prob=pred))
    error=np.mean([np.square(np.array(r['prob'])-np.eye(3)[r['label']]).sum(axis=1) for r in probes],axis=0)
    gate=all(b<=a-(.005 if name in ('全程','末段') else 0) for name,(a,b) in stats.items()) and len(probes)>=16 and error[1]<=error[0]-.005
    result=dict(parent=PARENT_SHA,candidate=digest(checkpoint),historical=len(blocked),cross=cross,
                counts=[int(sum(groups<64)),len(dev)],metrics=stats,probe_brier=error.tolist(),probes=probes,
                outcomes=[g['result'] for g in games],gate=bool(gate))
    write(OUT/'result.json',result)
    write(DOC/'result.json',result)
    print(stats,error,gate)


if __name__=='__main__':
    main()
