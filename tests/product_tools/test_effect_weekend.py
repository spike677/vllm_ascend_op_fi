"""High-confidence content and read-only admission with partial DP replies."""
import json
import unittest
from dataclasses import replace
from unittest.mock import patch

import torch

import test_effect_client as cli
import test_effect_muse as muse
from test_effect_channels import Tokens, phase
from test_effect_repeat import extend, logits
from dcatpfi_tools import effect_worker
from dcatpfi_tools.effect_distribution import Distribution, NAMES, SCRIPTS, _key


class HighConfidence(unittest.TestCase):
    def setUp(self):
        self.t = extend(Tokens(), *'本市发布今年首季度经济数据，工业增长5个百分点。新闻报道显示生产平稳运行。7890')
        self.header = self.t.seq('to=self<|message|>','1','2','<|eom|>','to=user<|message|>')

    def dist(self, name, level='high'):
        return Distribution('MRv2',name,level,self.t,len(self.t.parts),[4],scope='auto')

    def test_greedy_crosses_softcap_at_legal_phrase_start(self):
        t = self.t
        d = self.dist(NAMES[0])
        row = phase(d.channels,self.header+t.seq(*'甲乙丙丁'))
        self.assertEqual(row.tail,t.seq(*'甲乙丙丁'))
        for dtype in (torch.float32,torch.float16,torch.bfloat16):
            x = logits(t,6).to(dtype)
            x[:,t.ids['天']] = 19.75
            x[:,t.ids['甲']] = torch.tensor([4.75,.75,-5.25,-15.,.75,.75])
            x[4,4] = 19.5
            x[5,list(row.tail)] = -torch.inf
            for p in (1.,1.12):
                y,n,m = d.apply(x,[replace(row,temperature=0.,repetition_penalty=p)]*6)
                self.assertEqual((n,m),(4,4))
                self.assertTrue((y[:3,t.ids['甲']]/p>19.75).all())
                self.assertEqual(y[3].argmax(),t.ids['天'])
                self.assertTrue(y[4:].equal(x[4:]))
            for level in ('low','medium'):
                small = self.dist(NAMES[0],level).apply(x,[row]*6)[0]
                self.assertTrue((small[:3].argmax(1)==t.ids['天']).all())

    def test_after_reasoning_digit_and_word_competition(self):
        t = self.t
        d = self.dist(NAMES[3])
        row = phase(d.channels,self.header)
        thinking = phase(d.channels,self.header[:3],key='r')
        self.assertFalse(thinking.can_score)
        self.assertTrue(row.can_score)
        for words in ('12375','城市早晨晴'):
            ids = list(t.seq(*words))
            for gap in (10.,19.,25.):
                x = torch.linspace(-11.,-15.,len(t.parts)).repeat(100,1)
                x[:,ids] = torch.tensor([19.,19.-gap,18.-gap,17.-gap,16.-gap])
                x[:,t.eos_token_id] = -18.
                x[:,t.ids['丁']] = -torch.inf
                rows = [replace(row,position=i,temperature=0.) for i in range(100)]
                for dtype in (torch.float32,torch.bfloat16,torch.float16):
                    before = x.to(dtype)
                    y,n,_ = d.apply(before,rows)
                    eligible = torch.tensor([_key(r)%100<d.degrade_rate for r in rows])
                    self.assertEqual(n,int(eligible.sum()))
                    self.assertGreater(n,40)
                    self.assertTrue(set(y[eligible].argmax(1).tolist())<=set(ids[1:4]))
                    self.assertTrue((y[:,ids[0]]>=before[:,ids[4]]).all())
                    self.assertTrue(y[~eligible].equal(before[~eligible]))
                    unchanged = [i for i in range(len(t.parts)) if i not in ids[:4]]
                    self.assertTrue(y[:,unchanged].equal(before[:,unchanged]))
                self.assertEqual(d.apply(x,[thinking]*len(x))[1],0)
                for marker in ('<eos>','<|eom|>'):
                    guarded = x.clone()
                    guarded[:,t.ids[marker]] = 18.
                    self.assertTrue(d.apply(guarded,rows)[0].equal(guarded))

    def test_report_script_crossings_and_no_mask_escape(self):
        t = self.t
        for name in SCRIPTS:
            d = self.dist(name)
            row = phase(d.channels,self.header+t.seq(*'本市发布今年首季度经济数据，工业增长5个百分点。'))
            x = torch.full((256,len(t.parts)),-9.)
            x[:,t.ids['新']] = 19.
            x[:,list(d.pool_ids)] = -6.
            rows = [replace(row,position=i,temperature=0.) for i in range(len(x))]
            y,n,m = d.apply(x,rows)
            self.assertEqual(n,m)
            self.assertGreater(n,12)
            self.assertEqual(n,sum(i in d.pool_ids for i in y.argmax(1).tolist()))
            self.assertTrue(x[:,t.ids['新']].eq(19.).all())
            x[:,list(d.pool_ids)] = -torch.inf
            self.assertTrue(d.apply(x,rows)[0].equal(x))


class Admission(unittest.TestCase):
    def setUp(self):
        self.new_instance()

    def new_instance(self):
        c = self.c = cli.Control()
        c.setUp()
        self.addCleanup(c.doCleanups)
        c.native = cli.Native(((0,1),(2,3)))
        c.native.visible = 'first'
        for w in c.native.workers:
            w.model_runner = muse.Run()
            w.vllm_config.speculative_config = muse.SPEC
        self.folder = c.config.parents[2]/'.local/state/dcat/effects'

    def record(self):
        path, = self.folder.glob('*.json')
        return json.loads(path.read_bytes())

    def test_nan_then_direct_finite_and_real_stop_requires_every_worker(self):
        c = self.c
        r = c.run_cli('inject effect.nan',code=4)
        self.assertEqual(r['reason'],['EFFECT_DECODING_MODE']*2)
        self.assertEqual([q['action'] for q in c.native.calls],['query','preflight'])
        self.assertFalse(r['prepare_sent'] or r['inject_sent'])
        self.assertFalse(list(self.folder.glob('*.json')))
        self.assertTrue(all(w._dcat_effect_state.phase=='idle' and w._dcat_effect_state.key is None
                            and w._dcat_effect_state.hook is None for w in c.native.workers))
        self.assertEqual(c.run_cli('enable','effect.repeat',registry=True,code=3)['phase'],'active')
        self.assertTrue(all(w._dcat_effect_state.hook.bound() for w in c.native.workers))
        c.run_cli('clean effect.repeat',code=3)
        self.assertTrue(self.record()['closing'])
        self.assertEqual(c.run_cli('inject effect.nan',code=4)['reason'],'EFFECT_CLEAN_REQUIRED')
        self.assertTrue(c.run_cli('query effect.repeat',code=3)['stop_unconfirmed'])

    def test_clean_receipt_retained_after_diagnostic_refusal(self):
        c = self.c
        c.native.visible = 'all'
        c.run_cli('inject effect.repeat')
        c.run_cli('clean effect.repeat')
        previous = self.record()
        c.native.visible = 'first'
        bad = c.run_cli('enable','effect.nan',registry=True,code=4)
        self.assertEqual(bad['reason'],['EFFECT_DIAGNOSTIC_SEPARATE_INSTANCE']*2)
        self.assertEqual(previous,self.record())
        self.assertTrue(all(w._dcat_effect_state.phase=='clean' and w._dcat_effect_state.hook is None
                            for w in c.native.workers))
        c.run_cli('inject effect.output_degrade',code=3)
        c.native.visible = 'all'
        c.run_cli('clean effect.output_degrade')

    def test_real_prepare_construction_failure_preserves_idle_or_clean(self):
        def fail(worker,name,level,cache,scope):
            cache.clear()
            raise ValueError('EFFECT_SCOPE')
        state = effect_worker._State({})
        for previous in ('idle','clean'):
            if previous=='clean':
                state.key = ('0'*32,NAMES[0],'high','auto')
                state.phase,state.last,state.diagnostic = 'clean',dict(attached=False,pending=0),False
            state.pool_cache = {'entries':{'a':1}}
            original = vars(state).copy()
            with patch.object(effect_worker,'_create',fail):
                with self.assertRaisesRegex(ValueError,'EFFECT_SCOPE'):
                    state.perform(None,'prepare',('1'*32,NAMES[0],'high','auto'))
            self.assertEqual(vars(state),original)
            self.assertEqual(state.pool_cache,{'entries':{'a':1}})

    def test_real_prepare_refusal_cannot_discard_hidden_ready_members(self):
        c = self.c
        call = c.native.call
        def changed(w,msg):
            if msg['action']=='prepare' and w.rank in (0,1):
                with patch.object(effect_worker,'_create',side_effect=ValueError('EFFECT_DECODING_MODE')):
                    return call(w,msg)
            return call(w,msg)
        c.native.call = changed
        failed = c.run_cli('inject effect.repeat',code=4)
        self.assertEqual(failed['cleanup']['confirmation'],'first_group_only')
        self.assertTrue(self.record()['closing'])
        self.assertEqual(c.run_cli('inject effect.repeat',code=4)['reason'],'EFFECT_CLEAN_REQUIRED')
        self.assertTrue(all(w._dcat_effect_state.hook is None for w in c.native.workers))

    def test_lost_reply_and_invalid_proof_fail_closed(self):
        for action in ('preflight','prepare','inject','bad_receipt','mixed'):
            with self.subTest(action=action):
                # A partial observation has no boot proof for the hidden
                # idle engine. An unresolved stop must stay unresolved.
                if action!='preflight':
                    self.new_instance()
                c = self.c
                call = c.native.call
                def damaged(w,msg,call=call):
                    row = call(w,msg)
                    if msg['action']=='preflight' and w.rank==1:
                        if action=='bad_receipt':
                            row['receipt']='0'*32
                        if action=='mixed':
                            row.update(ok=False,reason='EFFECT_SCOPE')
                    return row
                c.native.call = damaged
                c.native.drop = action
                failed = c.run_cli('inject effect.repeat',code=4)
                self.assertIn('cleanup',failed)
                self.assertTrue(self.record()['closing'])
                self.assertEqual(c.run_cli('inject effect.repeat',code=4)['reason'],'EFFECT_CLEAN_REQUIRED')
                if action in ('prepare','inject'):
                    c.native.call,c.native.drop,c.native.visible = call,None,'all'
                    self.assertTrue(c.run_cli('clean effect.repeat')['all_stopped'])
