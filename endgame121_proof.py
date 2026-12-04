"""有预算的 strict121 完全信息残局证明。结果为当前走棋方的 -1/0/+1，未知用 None。"""
from collections import Counter

import rules121 as rules


def best_proven(values):
    if 1 in values:
        return 1
    if not values or None in values:
        return None
    return max(values)


class ProofSearch:
    """逐层全宽搜索，可暂停并从同一分支继续。所有计数属于当前这条路径。"""

    def __init__(self, board, player, ply, repetitions, max_depth=240):
        self.counts = Counter(repetitions or {(tuple(board), player): 1})
        winner, reason = rules.terminal(board, player, ply, self.counts)
        self.terminal_value = None
        if winner is not None and reason != "max_ply":
            self.terminal_value = 0 if winner == 0 else 1 if winner == player else -1
        self.moves = [] if winner is not None else [path for _, path in rules.get_all_moves(board, player)]
        self.values = {tuple(path): None for path in self.moves}
        self.nodes = 0
        self.depth = 0
        self.done = not self.moves
        if winner is None and not self.moves:
            self.terminal_value = 0
        self.worker = self._layers(board, player, ply, min(max_depth, max(0, 240-ply)))

    def _after(self, board, player, ply, path, depth):
        child = rules.apply_move(board, path)
        key = (tuple(child), 3-player)
        self.counts[key] += 1
        try:
            value = yield from self._solve(child, 3-player, ply+1, depth-1)
            return None if value is None else -value
        finally:
            self.counts[key] -= 1
            if not self.counts[key]:
                del self.counts[key]

    def _solve(self, board, player, ply, depth):
        self.nodes += 1
        yield
        winner, reason = rules.terminal(board, player, ply, self.counts)
        if winner is not None:
            if reason == 'max_ply':
                return None
            return 0 if winner == 0 else 1 if winner == player else -1
        if depth == 0:
            return None
        legal = rules.get_all_moves(board, player)
        if not legal:
            return 0
        goal = rules.GOAL[player]
        legal.sort(key=lambda move: move[0] not in goal and move[1][-1] in goal, reverse=True)
        results = []
        for _, path in legal:
            value = yield from self._after(board, player, ply, path, depth)
            if value == 1:
                return 1
            results.append(value)
        return best_proven(results)

    def _layers(self, board, player, ply, max_depth):
        for depth in range(1, max_depth+1):
            self.depth = depth
            for move in self.moves:
                path = tuple(move)
                if self.values[path] is None:
                    self.values[path] = yield from self._after(board, player, ply, path, depth)
            if all(v is not None for v in self.values.values()):
                break

    def advance(self, nodes, cancelled=lambda: False):
        for _ in range(nodes):
            if self.done or cancelled():
                break
            try:
                next(self.worker)
            except StopIteration:
                self.done = True
        return dict(values=self.values, root=self.terminal_value if self.done and not self.moves else best_proven(self.values.values()),
                    nodes=self.nodes, depth=self.depth)


def prove_moves(board, player, ply, repetitions, *, max_nodes=5000, max_depth=240,
                cancelled=lambda: False):
    run = ProofSearch(board, player, ply, repetitions, max_depth)
    return run.advance(max_nodes, cancelled)


def relevant(board, moves):
    return len(moves)<=10 or any(sum(board[i]==p for i in rules.GOAL[p])>=8 for p in (1,2))


def probabilities(value):
    return [float(value==v) for v in (1,0,-1)]


def apply_proof(snapshot, proof, paths, visits, child_values, valid_visits, limit):
    """保留真实MCTS次数。即使未访问也展示已证明的必胜招。"""
    scores=proof['values']
    def rank(i):
        value=scores[tuple(paths[i])]
        priority=0 if value==1 else 2 if value==-1 else 1
        return priority,-visits[i],i
    candidates=[]
    for i in sorted(range(len(paths)),key=rank)[:limit]:
        value=scores[tuple(paths[i])]
        wd=child_values[i] if value is None else probabilities(value)
        candidates.append(dict(rank=len(candidates)+1,path=list(paths[i]),visits=int(visits[i]),
                               wdl=wd,estimated_visits=int(valid_visits[i]),proven=value is not None,
                               partial=value is None and valid_visits[i]<visits[i]))
    snapshot.update(candidates=candidates,proven=proof['root'] is not None)
    if snapshot['proven']:
        probs=probabilities(proof['root'])
        snapshot['p1_wdl']=probs if snapshot['player']==1 else probs[::-1]
        snapshot['text']='规则已证 · 双方最优应对'
    return snapshot
