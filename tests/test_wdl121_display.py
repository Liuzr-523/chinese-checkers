import copy,hashlib,json,tempfile,unittest
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import patch
import rules121 as r
from wdl121_display import WDLAnalysis,ModelPredictor,format_probabilities,position_key,terminal_text,top_candidates

class ManualExecutor:
    def __init__(self):self.jobs=[]
    def submit(self,fn,*args):
        f=Future();self.jobs.append((f,fn,args));return f
    def shutdown(self,**kwargs):pass

class WDLDisplayTests(unittest.TestCase):
    def test_player_two_mapping_and_invalid_probabilities(self):
        text=format_probabilities([.6,.1,.3],2)
        self.assertIn('P1胜 30.0%',text);self.assertIn('P2胜 60.0%',text);self.assertIn('未校准',text)
        for probabilities in ([.7,.7,-.4],[float('nan'),0,1],[0,0,0]):
            with self.assertRaises(ValueError):format_probabilities(probabilities,1)

    def test_missing_checkpoint_and_bad_hash_do_not_fabricate_winrate(self):
        with tempfile.TemporaryDirectory() as folder,patch.dict('os.environ',{},clear=True):
            pointer=Path(folder)/'pointer.json';predict=ModelPredictor(pointer)
            self.assertEqual(predict(r.init_board(),1,0,{}),'胜率模型尚未生成')
            checkpoint=Path(folder)/'model.pt';checkpoint.write_bytes(b'bad')
            pointer.write_text(json.dumps(dict(checkpoint=str(checkpoint),sha256='wrong')))
            with self.assertRaises(ValueError):predict(r.init_board(),1,0,{})

    def test_real_wdl_checkpoint_is_loaded_as_a_separate_analysis_model(self):
        import torch
        from az121 import Net121
        from wdl121 import WDLNet121
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as folder,patch.dict('os.environ',{},clear=True):
            path=Path(folder)/'candidate.pt';base=Net121(width=4,canonical=True)
            WDLNet121.from_v3(base).save(path)
            pointer=Path(folder)/'display.json';pointer.write_text(json.dumps(dict(checkpoint=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),role='experimental',calibrated=False)))
            predictor=ModelPredictor(pointer);result=predictor(r.init_board(),2,0,{});text=result['text']
            self.assertEqual(len(result['candidates']),5)
            self.assertEqual(result['simulations'],128)
            self.assertIn('P1胜 33.3%',text);self.assertIn('未校准',text)
            self.assertIsNot(predictor.model,base)
            legacy=Path(folder)/'legacy.pt';base.save(legacy)
            with patch.dict('os.environ',{'CC121_WDL_MODEL':str(legacy)}):
                with self.assertRaises(ValueError):predictor(r.init_board(),1,0,{})

    def test_top_candidates_use_root_win_probability_and_keep_distinct_paths(self):
        info=dict(paths=[[1,4],[2,4],[3,5],[4,6]],visits=[3,7,2,0],child_wdl=[[.2,.6,.2],[.6,.1,.3],None,[1,0,0]],child_wdl_visits=[3,6,0,0])
        cs=top_candidates(info)
        self.assertEqual(cs[0]['path'],[2,4]);self.assertEqual(cs[1]['path'],[1,4])
        self.assertEqual(cs[0]['wdl'][0],.6);self.assertTrue(cs[0]['partial'])
        self.assertIsNone(cs[2]['wdl']);self.assertIsNone(cs[3]['wdl'])
        with self.assertRaises(ValueError):top_candidates(info,2)

    def test_board_percentage_badges_distinguish_same_endpoint_and_use_pwin(self):
        import gui121
        candidates=[dict(rank=i+1,path=[i+1,16],visits=10,wdl=[.6,.1,.3]) for i in range(5)]
        badges=gui121.candidate_badges(candidates)
        self.assertEqual(len(badges),5)
        self.assertEqual([b['label'] for b in badges],[f'{i+1} · 60.0%' for i in range(5)])
        for i,b in enumerate(badges):
            self.assertTrue(gui121.pygame.Rect(8,112,854,718).contains(b['rect']))
            for other in badges[:i]:self.assertFalse(b['rect'].colliderect(other['rect']))
        self.assertEqual(len(gui121.candidate_badges(candidates,selected=2)),1)
        candidates[0]['wdl']=None
        self.assertIn('未估计',gui121.candidate_badges(candidates)[0]['label'])

    def test_stale_move_undo_generation_and_history_are_rejected(self):
        executor=ManualExecutor();a=WDLAnalysis(executor=executor);g=r.Game()
        a.update(g,0);old=executor.jobs[0][0]
        g.play(r.get_all_moves(g.board,g.player)[0][1]);a.update(g,0)
        old.set_result('旧局面预测不得显示')
        self.assertNotIn('旧局面',a.update(g,0));self.assertEqual(len(executor.jobs),2)
        executor.jobs[1][0].set_result('当前估计');self.assertEqual(a.update(g,0),'当前估计')
        g.undo();self.assertNotEqual(a.update(g,1),'当前估计')
        key=position_key(g,1);g.repetitions[(tuple(g.board),g.player)]+=1
        self.assertNotEqual(key,position_key(g,1))

    def test_one_request_per_position_animation_and_errors(self):
        executor=ManualExecutor();a=WDLAnalysis(executor=executor);g=r.Game()
        self.assertIn('动画',a.update(g,0,True));self.assertEqual(a.status,'animating');self.assertEqual(len(executor.jobs),0)
        a.update(g,0);self.assertEqual(a.status,'computing');a.update(g,0);self.assertEqual(len(executor.jobs),1)
        executor.jobs[0][0].set_exception(ValueError('坏模型'))
        self.assertIn('坏模型',a.update(g,0));self.assertEqual(a.status,'error');a.update(g,0);self.assertEqual(len(executor.jobs),1)

    def test_structured_status_for_missing_and_ready_states(self):
        executor=ManualExecutor();a=WDLAnalysis(executor=executor);g=r.Game()
        a.update(g,0);self.assertEqual(a.status,'computing')
        executor.jobs[0][0].set_result('胜率模型尚未生成')
        self.assertEqual(a.update(g,0),'胜率模型尚未生成')
        self.assertEqual(a.status,'missing')
        g.play(r.get_all_moves(g.board,g.player)[0][1])
        a.update(g,1);self.assertEqual(a.status,'computing')
        executor.jobs[1][0].set_result(dict(text='ok',p1_wdl=[0.52,0.03,0.45],candidates=[],simulations=128))
        self.assertEqual(a.update(g,1),'ok')
        self.assertEqual(a.status,'ready')
        self.assertEqual(a.root_probs,[0.52,0.03,0.45])

    def test_terminal_rules_are_not_model_estimates_and_limit_is_not_true_draw(self):
        g=r.Game();g.ply=240
        self.assertIn('截断',terminal_text(g));self.assertNotIn('100%',terminal_text(g))
        g=r.Game();g.repetitions[(tuple(g.board),g.player)]=3
        executor=ManualExecutor();a=WDLAnalysis(executor=executor)
        self.assertEqual(a.update(g,0),'规则确定结果：和棋 100%');self.assertEqual(a.status,'terminal');self.assertEqual(len(executor.jobs),0)
        b=[0]*121
        for i in r.GOAL[2]:b[i]=2
        for i in range(40,50):b[i]=1
        g=r.Game(board=b,player=1)
        self.assertEqual(terminal_text(g),'规则确定结果：P2胜 100%')

    def test_terminal_and_animation_update_text_property_in_sync(self):
        executor=ManualExecutor();a=WDLAnalysis(executor=executor);g=r.Game()
        ret_anim=a.update(g,0,animation=True)
        self.assertEqual(a.status,'animating')
        self.assertEqual(a.text,ret_anim)
        self.assertIn('动画',a.text)
        g_limit=r.Game();g_limit.ply=240
        ret_lim=a.update(g_limit,1)
        self.assertEqual(a.status,'terminal')
        self.assertEqual(a.text,ret_lim)
        self.assertIn('截断',a.text)
        self.assertNotIn('100%',a.text)

    def test_live_stream_updates_and_cancels_on_move_undo_or_pause(self):
        import threading,time
        events=[]

        class StreamingPredictor:
            def stream_search(self,board,player,ply,repetitions,stop_event,on_update):
                events.append((ply,stop_event))
                for sims in (16,48):
                    if stop_event.is_set():
                        return
                    on_update(dict(
                        text=f'实验候选·模型估计·未校准：ply={ply} sims={sims}',
                        p1_wdl=[0.52,0.03,0.45],
                        candidates=[dict(rank=1,path=[3,16],visits=sims,wdl=[0.52,0.03,0.45],estimated_visits=sims,partial=False)],
                        player=player,
                        simulations=sims,
                        speed=200.0,
                    ),True)
                    stop_event.wait(0.05)

        a=WDLAnalysis(predictor=StreamingPredictor(),live=True)
        try:
            g=r.Game()
            a.update(g,0)
            deadline=time.monotonic()+2.0
            while time.monotonic()<deadline and a.simulations<48:
                a.update(g,0)
                time.sleep(0.01)
            self.assertEqual(a.status,'ready')
            self.assertEqual(a.simulations,48)
            self.assertTrue(a.pondering)
            first_stop=events[0][1]

            # Play a move -> cancels first live search and clears old candidates immediately
            g.play(r.get_all_moves(g.board,g.player)[0][1])
            a.update(g,1)
            self.assertTrue(first_stop.is_set())
            self.assertEqual(a.candidates,[])
            self.assertEqual(a.simulations,0)

            # Wait for new position to stream in
            deadline=time.monotonic()+2.0
            while time.monotonic()<deadline and a.simulations<16:
                a.update(g,1)
                time.sleep(0.01)
            self.assertIn('ply=1',a.text)
            second_stop=events[-1][1]

            # Pause (quiet mode) cancels active search immediately
            a.update(g,1,paused=True)
            self.assertTrue(second_stop.is_set())
            self.assertFalse(a.pondering)

            # Undo back to ply 0 with new generation clears old candidates and recomputes
            g.undo()
            a.update(g,2,paused=False)
            self.assertEqual(a.candidates,[])
            deadline=time.monotonic()+2.0
            while time.monotonic()<deadline and a.simulations<16:
                a.update(g,2,paused=False)
                time.sleep(0.01)
            self.assertIn('ply=0',a.text)
        finally:
            a.close()

if __name__=='__main__':unittest.main()
