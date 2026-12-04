import os
import unittest
from collections import Counter
from threading import Event
from unittest.mock import patch

import rules121 as r
from endgame121_calibration import apply_reference
from endgame121_proof import ProofSearch, apply_proof, prove_moves
from gui121 import percent
from tests import test_mcts121_diagnostics as fixtures


class ProofTests(unittest.TestCase):
    def last(self,side):
        return fixtures.MCTSDiagnosticTests().strict_last_move(side)

    def test_strict_draw_and_win_take_priority_at_horizon(self):
        for side,expect in ((1,0),(2,1)):
            board,path=self.last(side)
            counts=Counter({(tuple(board),side):1})
            result=prove_moves(board,side,239,counts)
            self.assertEqual(result['values'][tuple(path)],expect)
            if side==2:
                self.assertEqual(result['root'],1)
            self.assertEqual(counts,Counter({(tuple(board),side):1}))

    def test_terminal_repetition_and_limit_are_distinct(self):
        b=r.init_board()
        counts=Counter({(tuple(b),1):3})
        self.assertEqual(prove_moves(b,1,240,counts)['root'],0)
        counts[(tuple(b),1)]=1
        result=prove_moves(b,1,240,counts)
        self.assertIsNone(result['root'])
        self.assertFalse(result['values'])
        self.assertIsNone(prove_moves(b,1,239,counts)['root'])

    def test_resumption_and_cancellation(self):
        board,_=self.last(2)
        job=ProofSearch(board,2,73,{})
        self.assertEqual(job.advance(10,lambda:True)['nodes'],0)
        for _ in range(10):
            split=job.advance(10)
        self.assertEqual(split,prove_moves(board,2,73,{},max_nodes=100))

    def test_proof_precedes_reference_and_tracks_real_visits(self):
        paths=[[3,4],[3,5]]
        snap=dict(player=2)
        proof=dict(root=1,values={(3,4):None,(3,5):1})
        apply_proof(snap,proof,paths,[16,0],[[.3,.2,.5],None],[16,0],5)
        apply_reference(snap,([.5,.1,.4],{(3,5):[.2,.1,.7]}))
        self.assertEqual(snap['p1_wdl'],[0,0,1])
        self.assertEqual(snap['candidates'][0]['wdl'],[1,0,0])
        self.assertEqual(snap['candidates'][0]['visits'],0)
        self.assertEqual(percent(.9998),'>99.9%')
        self.assertEqual(percent(1,True),'100.0%')

    def test_live_small_budget_completes_and_terminal_needs_no_model(self):
        import torch
        from wdl121 import WDLNet121
        from wdl121_display import ModelPredictor
        predictor=ModelPredictor()
        updates=[]
        def collect(val,running):
            updates.append((val,running))
        predictor.stream_search(r.init_board(),1,240,{},Event(),collect)
        self.assertIn('截断',updates[-1][0])
        torch.set_num_threads(1)
        with patch.object(predictor,'_ensure_model',return_value=(WDLNet121(),None)):
            with patch.dict(os.environ, CC121_WDL_MAX_SIMS='4'):
                predictor.stream_search(r.init_board(),1,0,{},Event(),collect)
            self.assertEqual((updates[-1][0]['simulations'],updates[-1][1]),(4,False))
