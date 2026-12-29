"""Exercise paired CLI and actual R3 validators with long, split synthetic requests."""
from pathlib import Path
from unittest.mock import patch
import json
import sys
import torch
import unittest
import test_cache_execution as cache
import test_roles_execution as roles
import test_text_execution as text
from test_text_execution import fixture, paired_text
import test_attention_execution as attention_case


# Keep inherited unittest methods out of automatic discovery. Each fixture
# runs only the additional schedule through the existing entry functions.
class LongRequests:
    early_boundary = True

    @torch.inference_mode()
    def drive(self, index, rid, req):
        long = index >= 10
        attention = isinstance(self, attention_case.Entry)
        assert req['max_tokens'] == 4
        # Preserve actual offsets, prompt token counts and a three-input decode suffix.
        # Start with a boundary-bearing control, then exceed the retained step count.
        count = 4097 if long else ((109 if attention else 207) if index in (1, 2) else 5)
        if long:
            spans = [list(range(4096)), [4096]] if index == 10 or (index == 11 and self.early_boundary) else [
                list(range(i,min(i+35,4097))) for i in range(0,4097,35)]
        elif attention:
            spans = [[0,1,2]] + [[i] for i in range(3,count)]
        else:
            spans = [list(range(i, min(i+2,count))) for i in range(0,count,2)]
        spans.extend([[p] for p in range(count,count+3)])
        for rank, runner in enumerate(self.case.runners):
            serving = rank // 2 == self.answers % 2
            if attention:
                with patch.dict(sys.modules, runner.loaded):
                    for axis in (spans if serving else [[]]):
                        runner.execute_model(fixture.batch(rid,axis),dummy_run=not serving)
            else:
                for axis in (spans if serving else [[]]):
                    runner.execute_model(fixture.batch(rid,axis))
        return count


class CacheRequests:
    @torch.inference_mode()
    def drive(self,index,rid,data):
        assert data['max_tokens']==8
        count=103 if index in (1, 2) else 1
        for idx,r in enumerate(self.case.runners):
            with patch.dict(sys.modules,r.loaded):
                if idx//2!=self.answers%2:
                    r.execute_model(cache.fixture.frame(ids=(),pages=()))
                    continue
                for pos in range(9, 9+count+7):
                    batch=cache.fixture.frame(pos,(rid,),(1,),start=pos==9,packed=pos%2==0)
                    batch.prefill=pos<9+count
                    r.execute_model(batch)
        return count


class RoleRequests:
    @torch.inference_mode()
    def drive(self,index,rid,data):
        assert data['max_tokens']==4
        count=103 if index in (3, 4) else 3
        sampled=[]
        for idx,r in enumerate(self.case.runners):
            with patch.dict(sys.modules,r.loaded):
                if idx//2!=self.answers%2:
                    r.execute_model(roles.local.text.batch(positions=()),dummy_run=True)
                    continue
                ids=[]
                for pos in range(count+3):
                    batch=roles.local.text.batch(key=rid,positions=[pos])
                    batch.greedy=data['temperature']==0
                    batch.discard=pos<count-1
                    output,counts=r.execute_model(batch)
                    assert counts.tolist()==[int(not batch.discard)]
                    if not batch.discard:
                        ids.append(int(output.sampled_token_ids[0,0]))
                sampled.append(ids)
        assert len(sampled)==2 and sampled[0]==sampled[1]
        self.tokens.append(sampled[0])
        return count


class LongEntry(unittest.TestCase):
    def run_group(self, driver, parent, *, early=True):
        class Trial(driver, parent):
            early_boundary = early

        case = Trial()
        self.addCleanup(case.doCleanups)
        case.setUp()
        for op in case.names:
            if op == 'b3.row18.norm_output':
                continue
            clip = op == 'b3.row6.position_clip'
            if not early and not clip:
                continue
            for binary in ('dcat','dcatpfi-registry'):
                with self.subTest(op=op, binary=binary):
                    event = paired_text.execute_entry(case, **case.variant(op), program=binary)
                    self.assertEqual(event['triggered'], early)
                    self.assertTrue(event['continued'] and event['state_restored'])
                    self.assertFalse(case.paused or case.blocked)
                    if clip:
                        self.assertEqual(event['boundary_reads'], 2 if early else 1)
                    for index in (0, 1):
                        chain = [wave['groups'][index] for wave in event['waves']]
                        for r in chain:
                            self.assertEqual(r['completed_steps'], r['retained_steps']+r['omitted_total'])
                        self.assertTrue(any(g['changed_and_read'] for g in chain))
                        self.assertGreater(chain[-1]['completed_steps'], 96)
                        self.assertFalse(chain[-1]['full_replay'])
                    if op == 'b3.row24.sampling_noise_bias':
                        last=event['waves'][-1]
                        self.assertFalse(last['hit'])
                        self.assertTrue(any(g['counter_evidence']['observed_change'] and
                                            not g['counter_evidence']['request_detail_complete'] and
                                            not g['counter_evidence']['repeat_observed']
                                            for g in last['groups']))

    def test_late_per_site_witness(self):
        import test_text_replica as ft
        from copy import deepcopy
        name='b3.row6.position_clip'
        spec=ft.adapter.TEXT_CONTRACTS[name]
        for trigger in (0,96,97,101,102):
            with self.subTest(trigger=trigger):
                c=ft.Replica()
                self.addCleanup(c.doCleanups)
                c.setUp()
                if trigger==101:
                    for r in c.runners:
                        table=r.owner.rotary_emb.cos_sin_cache
                        table[4096:4098].copy_(table[4095:4096].expand(2,-1))
                ft.bind_many(c)
                c.grant(name)
                b,stop=c.bind(name,0)
                for k in range(1,103):
                    pos=[4095,4096,4097] if k==trigger else [1,2,3]
                    b.runner.execute_model(ft.batch(key=f'id-{k}',positions=pos))
                snap=b.snapshot()
                axis=snap['replica_axis']
                self.assertEqual((len(axis['steps']),axis['omitted']),(96,6))
                reads=paired_text._clip_witnesses(spec,snap,None,32,8192)
                self.assertEqual(len(reads),3)
                self.assertEqual(snap['attempts']['hits'],0 if trigger in (0,101) else 3)
                for w in reads:
                    if trigger:
                        self.assertEqual(w['step'],trigger)
                        self.assertEqual(w['pairs'],[[4095,4095],[4096,4095],[4097,4095]])
                    else:
                        self.assertIsNone(w)
                if trigger:
                    with self.assertRaisesRegex(ValueError,'TEXT_POSITION_RANGE'):
                        paired_text._clip_witnesses(spec,snap,None,32,8192,position_limit=4097)
                    wrong=deepcopy(snap)
                    wrong['points'][0]['first_clip']['pairs'][1][1]=4096
                    with self.assertRaisesRegex(ValueError,'TEXT_DONOR'):
                        paired_text._clip_witnesses(spec,wrong,None,32,8192)
                    if trigger<=len(axis['steps']):
                        wrong=deepcopy(snap)
                        wrong['points'][0]['first_clip']['slot']=0
                        with self.assertRaisesRegex(ValueError,'TEXT_CLIP_PREFIX'):
                            paired_text._clip_witnesses(spec,wrong,None,32,8192)
                    wrong=deepcopy(snap)
                    del wrong['points'][1]['first_clip']
                    with self.assertRaisesRegex(ValueError,'TEXT_CLIP_DRIFT'):
                        paired_text._clip_witnesses(spec,wrong,snap,32,8192)
                self.assertTrue(b.step('drained',stop,name)['ready'])
                self.assertTrue(b.step('applied',stop,name)['bytes_verified'] and b.audit()['idle_audit'])
                self.assertTrue(c.doCleanups())

    def test_clip_failed_reader(self):
        import test_text_replica as ft
        c=ft.Replica()
        self.addCleanup(c.doCleanups)
        c.setUp()
        name='b3.row6.position_clip'
        c.grant(name)
        b,stop=c.bind(name,0)
        b.runner.owner.rotary_emb.fail=True
        with self.assertRaisesRegex(RuntimeError,'ROTARY_BACKEND'):
            b.runner.execute_model(ft.batch(positions=[4095,4096,4097]))
        self.assertNotIn('first_clip',b.snapshot()['points'][0])
        self.assertTrue(b.step('applied',stop,name)['restored'])

    def test_text(self):
        self.run_group(LongRequests, text.Entry)

    def test_late_clip_needs_boundary_proof(self):
        self.run_group(LongRequests, text.Entry, early=False)

    def test_attention(self):
        self.run_group(LongRequests, attention_case.Entry)

    def test_cache(self):
        self.run_group(CacheRequests, cache.Entry)

    def test_local(self):
        self.run_group(RoleRequests, roles.Entry)
