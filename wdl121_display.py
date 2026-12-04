"""独立后台WDL分析器；支持实时渐进MCTS分析，不改变棋手或冠军，不把旧标量伪装成胜率。"""
from endgame121_calibration import PARENT_SHA, apply_reference, reference
from endgame121_proof import ProofSearch, apply_proof, prove_moves, relevant
from collections import Counter
import hashlib, json, math, os, threading, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent
DEFAULT_POINTER = ROOT / 'nn_checkpoints/experiments/wdl121_loop_20261107/display_model.json'


def position_key(game, generation):
    history = tuple(sorted((tuple(b), p, n) for (b, p), n in game.repetitions.items() if n))
    return generation, tuple(game.board), game.player, game.ply, history


def _validate_probabilities(probabilities):
    probs = [float(x) for x in probabilities]
    if len(probs) != 3 or any(not math.isfinite(x) or x < 0 or x > 1 for x in probs) or abs(sum(probs) - 1) > 1e-4:
        raise ValueError('胜和负概率无效')
    return probs


def p1_perspective_probabilities(probabilities, player):
    win, draw, loss = _validate_probabilities(probabilities)
    p1, p2 = (win, loss) if player == 1 else (loss, win)
    return [p1, draw, p2]


def format_probabilities(probabilities, player):
    p1, draw, p2 = p1_perspective_probabilities(probabilities, player)
    return f'实验候选·模型估计·未校准：P1胜 {p1:.1%}  和 {draw:.1%}  P2胜 {p2:.1%}'


def terminal_text(game):
    return result_text(*game.result())


def result_text(winner, reason):
    if winner is None:
        return None
    if reason == 'max_ply':
        return '达到限步，结果截断；不作真实和棋胜率标签'
    if winner == 0:
        return '规则确定结果：和棋 100%'
    return f'规则确定结果：P{winner}胜 100%'


def known_result(board, player, ply, repetitions):
    import rules121 as rules
    winner, reason = rules.terminal(board, player, ply, repetitions)
    if winner is None and not rules.get_all_moves(board, player):
        winner, reason = 0, 'no_legal_moves'
    return result_text(winner, reason)


def top_candidates(info, limit=5):
    if not 3 <= limit <= 5:
        raise ValueError('候选数须为3至5')
    paths = info['paths']
    visits = info['visits']
    values = info['child_wdl']
    if len(paths) != len(visits) or len(paths) != len(values):
        raise ValueError('候选统计长度不符')
    result = []
    for rank, index in enumerate(sorted(range(len(paths)), key=lambda i: (-visits[i], i))[:limit], 1):
        value = values[index] if visits[index] > 0 else None
        if value is not None:
            # Reuse validation only; statistics are already root-player perspective.
            format_probabilities(value, 1)
            value = [float(x) for x in value]
        estimated = int(info.get('child_wdl_visits', visits)[index])
        result.append(dict(
            rank=rank,
            path=list(paths[index]),
            visits=int(visits[index]),
            wdl=value,
            estimated_visits=estimated,
            partial=estimated < visits[index],
        ))
    return result


class ModelPredictor:
    """只在分析线程中加载自己的模型实例，绝不共享棋手模型。"""
    def __init__(self, pointer=DEFAULT_POINTER, *, proofs=True, calibration=True):
        self.calibration = calibration
        self.calibration_parent = False
        self.proofs = proofs
        self.pointer = Path(pointer)
        self.fingerprint = None
        self.model = None

    def _ensure_model(self):
        explicit = os.environ.get('CC121_WDL_MODEL')
        if explicit:
            path = Path(explicit).expanduser().resolve()
            expected = None
        else:
            if not self.pointer.exists():
                return None, '胜率模型尚未生成'
            record = json.loads(self.pointer.read_text())
            path = Path(record['checkpoint']).expanduser()
            if not path.is_absolute():
                raise ValueError('分析模型指针须为绝对路径')
            expected = record['sha256']
        if not path.is_file():
            return None, '胜率模型尚未生成'
        stat = path.stat()
        fingerprint = (str(path), stat.st_mtime_ns, stat.st_size, expected)
        if self.fingerprint != fingerprint:
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if expected and actual != expected:
                raise ValueError('分析模型哈希不符')
            from wdl121 import WDLNet121
            model = WDLNet121.load(path)
            model.eval()
            model.requires_grad_(False)
            self.calibration_parent = actual == PARENT_SHA
            self.model = model
            self.fingerprint = fingerprint
        return self.model, None

    def __call__(self, board, player, ply, repetitions):
        known = known_result(board,player,ply,repetitions)
        if known is not None:
            return known
        model, missing = self._ensure_model()
        if missing is not None:
            return missing
        import torch
        from az121 import encode, search
        with torch.inference_mode():
            x = torch.from_numpy(encode(board, player, ply, repetitions, canonical=model.canonical)).unsqueeze(0)
            probs = model.predict_wdl(x)[0].tolist()
        _, info = search(model, board, player, ply, repetitions, simulations=128, wdl_stats=True)
        limit = int(os.environ.get('CC121_WDL_TOP_K', '5'))
        snapshot = dict(
            text=format_probabilities(probs, player),
            p1_wdl=p1_perspective_probabilities(probs, player),
            candidates=top_candidates(info, limit),
            player=player,
            simulations=info['nodes'],
        )

        ref = reference(board,player,info['root_wdl'],snapshot['candidates']) if self.calibration and self.calibration_parent and ply>=35 else None
        if self.proofs and relevant(board, info['paths']):
            proof = prove_moves(board, player, ply, repetitions)
            apply_proof(snapshot, proof, info['paths'], info['visits'], info['child_wdl'],
                        info['child_wdl_visits'], limit)
        if ref is not None:
            apply_reference(snapshot,ref)
        return snapshot

    def stream_search(self, board, player, ply, repetitions, stop_event, on_update):
        """渐进式实时MCTS分析：持续增加模拟量并通过 on_update 推送最新候选与胜率。"""
        known = known_result(board,player,ply,repetitions)
        if known is not None:
            on_update(known,False)
            return
        model, missing = self._ensure_model()
        if missing is not None:
            on_update(missing, False)
            return
        import numpy as np
        import torch
        import rules121 as r
        from az121 import Node, action_id, encode

        limit = int(os.environ.get('CC121_WDL_TOP_K', '5'))
        max_sims = int(os.environ.get('CC121_WDL_MAX_SIMS', '50000'))
        if max_sims<1:
            raise ValueError("分析模拟预算须为正整数")
        batch_size = 16
        started = time.monotonic()
        last_emit = 0.0

        model.eval()
        root = Node()
        history = Counter(repetitions or {(tuple(board), player): 1})
        canonical = getattr(model, 'canonical', False)
        leaf_wdl = None

        def expand(node, b, p, n, counts):
            nonlocal leaf_wdl
            leaf_wdl = None
            winner, reason = r.terminal(b, p, n, counts)
            if winner is not None:
                if reason != 'max_ply':
                    leaf_wdl = np.eye(3)[1 if winner == 0 else 0 if winner == p else 2]
                return 0.0 if winner == 0 else 1.0 if winner == p else -1.0
            moves = r.get_all_moves(b, p)
            if not moves:
                return 0.0
            ids = [action_id(s, path[-1], p, canonical) for s, path in moves]
            inputs = torch.from_numpy(encode(b, p, n, counts, canonical=canonical)).unsqueeze(0)
            logits, wdl_logits = model.forward_wdl(inputs)
            prob = wdl_logits.softmax(-1)
            leaf_wdl = prob[0].cpu().numpy()
            value = prob[:, 0] - prob[:, 2]
            probabilities = logits[0, ids].softmax(0).cpu().numpy()
            node.children = [(path, Node(float(prior))) for (_, path), prior in zip(moves, probabilities)]
            return float(value[0])

        with torch.inference_mode():
            expand(root, board, player, ply, history)
            initial_wdl = leaf_wdl.tolist() if leaf_wdl is not None else [1 / 3, 1 / 3, 1 / 3]
            if root.children is None:
                on_update(dict(
                    text=format_probabilities(initial_wdl, player),
                    p1_wdl=p1_perspective_probabilities(initial_wdl, player),
                    candidates=[],
                    player=player,
                    simulations=0,
                    speed=0.0,
                ), False)
                return

            ref = None
            proof = None
            proof_run = ProofSearch(board, player, ply, history) if self.proofs and relevant(board, root.children) else None
            completed = 0
            while completed < max_sims and not stop_event.is_set():
                step_target = min(max_sims, completed + batch_size)
                while completed < step_target and not stop_event.is_set():
                    node = root
                    b = board
                    p = player
                    n = ply
                    counts = history.copy()
                    trace = [root]
                    while node.children:
                        path, child = max(
                            node.children,
                            key=lambda edge: (-edge[1].q if edge[1].visits else 0.0)
                            + 1.5 * edge[1].prior * math.sqrt(node.visits + 1) / (1 + edge[1].visits),
                        )
                        b = r.apply_move(b, path)
                        p = 3 - p
                        n += 1
                        counts[(tuple(b), p)] += 1
                        node = child
                        trace.append(node)
                    value = expand(node, b, p, n, counts)
                    probability = leaf_wdl
                    for visited in reversed(trace):
                        visited.visits += 1
                        visited.total += value
                        value = -value
                        if probability is not None:
                            if not hasattr(visited, 'wdl_total'):
                                visited.wdl_total = np.zeros(3)
                                visited.wdl_visits = 0
                            visited.wdl_total += probability
                            visited.wdl_visits += 1
                            probability = probability[[2, 1, 0]]
                    completed += 1

                if stop_event.is_set():
                    break

                now = time.monotonic()
                if now-last_emit >= 0.14 or completed in (16,32,128,max_sims):
                    last_emit = now
                    elapsed = max(1e-3, now - started)
                    visits = [child.visits for _, child in root.children]
                    child_wdl = [
                        (child.wdl_total / child.wdl_visits)[[2, 1, 0]].tolist()
                        if getattr(child, 'wdl_visits', 0) else None
                        for _, child in root.children
                    ]
                    child_wdl_visits = [getattr(child, 'wdl_visits', 0) for _, child in root.children]
                    root_probs = (
                        (root.wdl_total / root.wdl_visits).tolist()
                        if getattr(root, 'wdl_visits', 0) else initial_wdl
                    )
                    info = dict(
                        paths=[path for path, _ in root.children],
                        visits=visits,
                        child_wdl=child_wdl,
                        child_wdl_visits=child_wdl_visits,
                    )
                    still_running = completed < max_sims
                    snapshot = dict(
                        text=format_probabilities(root_probs, player),
                        p1_wdl=p1_perspective_probabilities(root_probs, player),
                        candidates=top_candidates(info, limit),
                        player=player,
                        simulations=completed,
                        speed=completed / elapsed,
                    )
                    if completed==128 and self.calibration and self.calibration_parent and ply>=35:
                        ref=reference(board,player,root_probs,snapshot["candidates"])
                    if proof_run is not None and not proof_run.done:
                        proof = proof_run.advance(5000 if proof is None else 256, stop_event.is_set)
                    if proof:
                        apply_proof(snapshot, proof, info['paths'], visits, child_wdl, child_wdl_visits, limit)
                    if ref is not None:
                        apply_reference(snapshot,ref)
                    on_update(snapshot, still_running)


class WDLAnalysis:
    def __init__(self, predictor=None, executor=None, live=None):
        self._live_mode = (predictor is None and executor is None) if live is None else bool(live)
        self.predictor = predictor or ModelPredictor()
        self.pool = executor or ThreadPoolExecutor(max_workers=1, thread_name_prefix='胜率分析')
        self.future = None
        self.pending_key = None
        self.current_key = None
        self.completed_key = None
        self.status = 'missing'
        self.text = '胜率模型尚未生成'
        self.candidates = []
        self.root_probs = None
        self.simulations = 0
        self.speed = 0.0
        self.pondering = False
        self.error_detail = ''
        self._lock = threading.Lock()
        self._stop_event = None
        self._live_snapshot = None  # (key, value, still_running, is_error)

    def _cancel_live(self):
        if self._stop_event is not None:
            self._stop_event.set()
            self._stop_event = None
        self.pondering = False
        with self._lock:
            self._live_snapshot = None

    def _run_live_job(self, key, board, player, ply, repetitions, stop_event):
        def on_update(value, still_running):
            if stop_event.is_set():
                return
            with self._lock:
                self._live_snapshot = (key, value, still_running, False)

        try:
            self.predictor.stream_search(board, player, ply, repetitions, stop_event, on_update)
        except Exception as exc:
            if not stop_event.is_set():
                with self._lock:
                    self._live_snapshot = (key, str(exc), False, True)

    def _apply_value(self, value, failed=False, still_running=False):
        if failed:
            err_msg = str(value)
            self.status = 'error'
            self.error_detail = err_msg[:80]
            self.text = '胜率分析不可用：' + err_msg[:45]
            self.candidates = []
            self.root_probs = None
            self.simulations = 0
            self.speed = 0.0
            self.pondering = False
        elif isinstance(value, dict):
            self.status = 'ready'
            self.text = value['text']
            self.candidates = value['candidates']
            self.root_probs = value.get('p1_wdl')
            self.simulations = int(value.get('simulations', 128))
            self.speed = float(value.get('speed', 0.0))
            self.pondering = bool(still_running)
            self.error_detail = ''
        else:
            self.text = str(value)
            self.candidates = []
            self.root_probs = None
            self.simulations = 0
            self.speed = 0.0
            self.pondering = False
            self.error_detail = ''
            self.status = 'missing' if '尚未生成' in self.text else 'ready'

    def update(self, game, generation, animation=False, paused=False):
        key = position_key(game, generation)
        if key != self.current_key:
            self._cancel_live()
            self.current_key = key
            self.status = 'computing'
            self.text = '模型估计更新中…'
            self.completed_key = None
            self.candidates = []
            self.root_probs = None
            self.simulations = 0
            self.speed = 0.0
            self.pondering = False
            self.error_detail = ''
            with self._lock:
                self._live_snapshot = None

        if paused:
            self._cancel_live()
            if self.future is not None and self.future.done():
                self.future = None
                self.pending_key = None
            return self.text

        # Consume streaming snapshot if live mode is active
        if self._live_mode:
            snap = None
            with self._lock:
                if self._live_snapshot is not None:
                    snap = self._live_snapshot
                    self._live_snapshot = None
            if snap is not None:
                skey, value, still_running, is_error = snap
                if skey == key:
                    self._apply_value(value, failed=is_error, still_running=still_running)
                    if not still_running:
                        self.completed_key = key
            if self.future is not None and self.future.done():
                self.future = None
                self.pending_key = None
        elif self.future is not None and self.future.done():
            failed = False
            try:
                value = self.future.result()
            except Exception as exc:
                failed = True
                value = str(exc)
            if self.pending_key == key:
                self._apply_value(value, failed=failed, still_running=False)
                self.completed_key = key
            self.future = None
            self.pending_key = None

        known = terminal_text(game)
        if known is not None:
            self._cancel_live()
            self.status = 'terminal'
            self.text = known
            self.candidates = []
            self.root_probs = None
            self.simulations = 0
            self.speed = 0.0
            self.completed_key = key
            return known
        if animation:
            self._cancel_live()
            self.status = 'animating'
            self.text = '走棋动画中，落子后更新胜率'
            self.candidates = []
            self.root_probs = None
            self.simulations = 0
            self.speed = 0.0
            self.completed_key = None
            return self.text
        if self.completed_key != key and self.future is None:
            self.status = 'computing' if self.simulations == 0 else 'ready'
            self.pending_key = key
            if self._live_mode:
                stop_event = threading.Event()
                self._stop_event = stop_event
                self.pondering = True
                self.future = self.pool.submit(
                    self._run_live_job,
                    key, game.board.copy(), game.player, game.ply, game.repetitions.copy(), stop_event,
                )
            else:
                self.future = self.pool.submit(
                    self.predictor, game.board.copy(), game.player, game.ply, game.repetitions.copy()
                )
        return self.text

    def close(self):
        self._cancel_live()
        self.pool.shutdown(wait=True, cancel_futures=True)
