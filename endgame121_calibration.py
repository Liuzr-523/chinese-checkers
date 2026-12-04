"""固定128模拟下的自弈概率参考。参数由首批训练组拟合，采用前须另批复核。"""
import math
import rules121 as rules

PARENT_SHA = '0e9d850853771c0b0d0e58d6bcddc7e972378548ea9c8bb4461b6a01cae8c79d'
WEIGHTS = (-0.6152438670762217, 1.2096932211451883, 2.041733676093119)


def features(board, side):
    other=3-side
    goals=[sum(board[i]==p for i in rules.GOAL[p]) for p in (side,other)]
    # Each player's signed advance along the axis between the two camps.
    progress=sum(y*(1 if p==1 else -1)*(1 if p==side else -1)
                 for (_,y),p in zip(rules.COORDS,board) if p)
    return [1.,(goals[0]-goals[1])/3,progress/30]


def adjust(probabilities, inputs, weights=WEIGHTS):
    win, draw, loss = probabilities
    if win*loss == 0:
        return list(probabilities)
    logit = math.log(win/loss) + sum(x*w for x,w in zip(inputs,weights))
    conditional = 1/(1+math.exp(-logit))
    return [(1-draw)*conditional, draw, (1-draw)*(1-conditional)]


def reference(board, player, root_wdl, candidates):
    """两个最常访问候选的固定128模拟参考，与后续实时访问量分别保存。"""
    by_path = {}
    for candidate in candidates[:2]:
        if candidate['wdl'] is not None:
            path = candidate['path']
            child = rules.apply_move(board, path)
            by_path[tuple(path)] = adjust(candidate['wdl'], features(child, player))
    root = adjust(root_wdl, features(board, player)) if root_wdl is not None else None
    return root, by_path


def apply_reference(snapshot, ref):
    root, by_path = ref
    if root is not None and not snapshot.get('proven'):
        snapshot['p1_wdl'] = root if snapshot['player']==1 else root[::-1]
        snapshot['text'] = '续弈估计 · 固定128模拟参考'
    for candidate in snapshot['candidates']:
        path = tuple(candidate['path'])
        if path in by_path and not candidate.get('proven'):
            candidate['wdl'] = by_path[path]
            candidate['reference'] = True
