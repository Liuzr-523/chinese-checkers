"""固定新版实时分析的显示候选，采集独立的重复续弈。"""
import argparse
import copy
import json
import os
from pathlib import Path
from threading import Event

import numpy as np
import torch
import rules121 as rules
from az121 import search
from curriculum121 import replay
from wdl121_data import identity, make_schedule
from wdl121_display import ModelPredictor

OUT = Path('nn_checkpoints/experiments/endgame121_20261204')
OLD = OUT.parent / 'wdl121_head_only_20261107'


def write(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False))


def display(predictor, game):
    updates = []
    predictor.stream_search(game.board, game.player, game.ply, game.repetitions,
                            Event(), lambda value, running: updates.append(value))
    return updates[-1]


def perspective_check(predictor, model):
    g = rules.Game()
    rows = []
    for side in (1, 2):
        result = display(predictor, g)
        _, raw = search(model, g.board, side, g.ply, g.repetitions, simulations=128, wdl_stats=True)
        indices = sorted(range(len(raw['visits'])), key=lambda i: -raw['visits'][i])[:5]
        for candidate, i in zip(result['candidates'], indices, strict=True):
            assert candidate['path'] == raw['paths'][i] and candidate['visits'] == raw['visits'][i]
            np.testing.assert_allclose(candidate['wdl'], raw['child_wdl'][i], atol=1e-6)
        np.testing.assert_allclose(result['p1_wdl'],raw['root_wdl'][::1 if side==1 else -1],atol=1e-6)
        rows.append(result)
        g.play(result['candidates'][0]['path'])
    write('视角核验.json',rows)


def play(model, game, seed, select=None):
    rng = np.random.default_rng(seed)
    paths = []
    while game.result()[0] is None:
        if select and select(game):
            break
        _, info = search(model, game.board, game.player, game.ply, game.repetitions,
                         simulations=8, rng=rng, noise=True)
        p = np.array(info['policy'])
        i = rng.choice(len(p), p=p) if len(paths)<12 else p.argmax()
        path = info['paths'][i]
        paths.append(path)
        game.play(path)
    return paths


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument('--confirmation',action='store_true')
    confirmation=parser.parse_args().confirmation
    first=OUT
    if confirmation:
        OUT=OUT.with_name(OUT.name+'_confirm')
    torch.set_num_threads(1)
    os.environ.update(CC121_WDL_MAX_SIMS='128',CC121_WDL_TOP_K='5')
    OUT.mkdir(exist_ok=False)
    predictor = ModelPredictor(proofs=False, calibration=False)
    model, err = predictor._ensure_model()
    assert not err
    perspective_check(predictor, model)
    blocked = set(json.loads((OLD/'history_exclusions.json').read_text())['orbits'])
    for name in ('games.jsonl','probe_games.jsonl'):
        for line in (OLD/name).read_text().splitlines():
            record=json.loads(line)
            g=replay(record['opening'])
            blocked.add(identity(g))
            for path in record['paths']:
                g.play(path)
                blocked.add(identity(g))
    if confirmation:
        for file in first.glob('组*.json'):
            rec=json.loads(file.read_text())
            root=replay(rec['opening'])
            blocked.add(identity(root))
            for arm in rec['options']:
                for trial in arm['trials']:
                    game=copy.deepcopy(root)
                    for path in [arm['path'],*trial['paths']]:
                        game.play(path)
                        blocked.add(identity(game))
    count=16 if confirmation else 24
    offset=10000 if confirmation else 0
    schedule = make_schedule(model, blocked, count=count, train=count//2, development=count//2,seed=120421+offset)
    write('开局.json',schedule)
    for row in schedule:
        group = row['group']
        g = replay(row['opening'])
        options = []
        snapshot={}
        def select(game):
            if confirmation and game.player != (1 if group%4<2 else 2):
                return False
            goals = [sum(game.board[i]==side for i in rules.GOAL[side]) for side in (1,2)]
            if game.ply<35 or (group%2 and max(goals)<9) or identity(game) in blocked:
                return False
            result = display(predictor,game)
            candidates=result['candidates'][:2]
            if len(candidates)!=2 or any(c['wdl'] is None for c in candidates):
                return False
            ids={identity(game)}
            for c in candidates:
                child=copy.deepcopy(game)
                child.play(c['path'])
                ids.add(identity(child))
            if len(ids)!=3 or ids & blocked:
                return False
            blocked.update(ids)
            snapshot.update(result)
            options.extend(candidates)
            return True
        prefix=row['opening']+play(model,g,120422+offset+group,select)
        records=[]
        if confirmation and options:
            wdl=snapshot['p1_wdl']
            options.append(dict(path=None,wdl=wdl if g.player==1 else wdl[::-1]))
        for c in options:
            trials=[]
            for repeat in range(8):
                child=copy.deepcopy(g)
                if c['path'] is not None:
                    child.play(c['path'])
                seed=120450+offset+group*100+repeat
                paths=play(model,child,seed)
                trials.append(dict(seed=seed,paths=paths,result=child.result()))
            records.append(dict(**c,trials=trials))
        write(f'组{group:02}.json',dict(group=group,opening=prefix,player=g.player,options=records))
        print('已完成候选续弈组',group,len(records),flush=True)


if __name__=='__main__':
    main()
