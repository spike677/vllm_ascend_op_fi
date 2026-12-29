"""Exercise actual effect controls with a deterministic MRv2 sharding/verification double."""
import unittest
from types import SimpleNamespace as NS

import torch

import test_effect_client as rpc
from test_effect_sampling import Sampling, NAMES, Tokenizer, V2Sampler, W, scores, register
from dcatpfi_tools.effect_transfer import Transfers

SPEC=NS(method='dflash',num_speculative_tokens=5)


class Verifier:
    num_speculative_steps=5

    def _verify(self, logits, draft_logits, draft_sampled, pos, cu_num_logits,
                idx_mapping, idx_mapping_np, expanded_idx_mapping, expanded_local_pos,
                verify_draft_sampled=None):
        processed=self.sampler.apply_sampling_params(logits,expanded_idx_mapping,idx_mapping,
                idx_mapping_np,pos,draft_sampled,expanded_local_pos,None)
        return processed,None,None

    def __call__(self, logits, draft_sampled, expanded_local_pos, idx_mapping_np, pos):
        idx=torch.tensor(idx_mapping_np)
        return self._verify(logits,self.cache,draft_sampled,pos,torch.tensor([0,len(pos)]),
                            idx,idx_mapping_np,idx.expand(len(pos)),expanded_local_pos)


class Shard:
    def __init__(self, local):
        self.local=local

    def shard_sampler_inputs(self,batch,grammar):
        ids=dict(zip(batch.idx_mapping_np,batch.req_ids,strict=True))
        return NS(idx_mapping_np=self.local,req_ids=[ids[k] for k in self.local]),None,None,None


class Bridge:
    def __init__(self):
        self.kv_connector=object()
        self.waits=0

    def pre_forward(self):
        return None

    def post_forward(self, finished_req_ids, defer_finalize=False):
        return NS(finished_recving={'a'})

    def finalize_step(self):
        self.waits+=1


class Run:
    decode_query_len=6
    num_speculative_steps=5
    model_state=NS(num_new_sampled_tokens_per_step=1)
    speculator=NS(draft_logits=object())
    tokenizer=Tokenizer()

    def __init__(self, accepted=2, local=None):
        self.accepted=accepted
        self.batch=NS(req_ids=['a','b'],idx_mapping_np=[2,0],num_draft_tokens=5,cu_num_logits_np=[0,6,7])
        self.sampler=V2Sampler()
        self.rejection_sampler=Verifier()
        self.rejection_sampler.sampler=self.sampler
        self.rejection_sampler.cache=self.speculator.draft_logits
        self.batch_sharder=None if local is None else Shard(local)
        self.kv_connector=Bridge()
        self.draft=[3]+[4]*5
        self.pos=4
        self.partial=False
        self.bad_prefix=False
        self.dup=False

    def sample(self,hidden_states,input_batch,grammar_output=None):
        b=input_batch
        if self.batch_sharder is not None:
            b=self.batch_sharder.shard_sampler_inputs(b,grammar_output)[0]
        for slot in b.idx_mapping_np:
            if slot==2:
                self.rejection_sampler(hidden_states[:6],torch.tensor(self.draft),
                        torch.arange(6),[slot],torch.arange(self.pos,self.pos+6))
            else:
                for _ in range(1+self.dup):
                    self.rejection_sampler(hidden_states[6:],torch.tensor([4]),
                            torch.tensor([0]),[slot],torch.tensor([0 if self.partial else 2]))
        a=self.accepted
        tokens=[3 if self.bad_prefix else 4]*a+[2]+[-1]*(5-a)
        counts=torch.tensor([a+1,int(not self.partial)])
        return NS(sampled_token_ids=torch.tensor([tokens,[4]+[-1]*5])),counts,torch.tensor([5-a,0])


def attach(r, name=NAMES[0], kv=False):
    h=Sampling(r,r.tokenizer,W,(7,),13,name,'high',spec=SPEC)
    if kv:
        h.transfer=Transfers(h,NS(kv_connector='MooncakeConnector',kv_role='kv_both',
                                  kv_connector_extra_config=dict(password='never-serialize')))
    h.attach()
    register(r)
    return h


class Muse(unittest.TestCase):
    def test_conditional_history_is_local_and_only_returned_prefix_counts(self):
        for a in (0,2,5):
            r=Run(a)
            h=attach(r)
            history=[]
            base=h.algorithm.apply
            def trace(x,rows,**kw):
                history.extend(t.tail for t in rows)
                return base(x,rows,**kw)
            h.algorithm.apply=trace
            x=scores(7)
            r.sample(x,r.batch)
            self.assertIsNone(h.reason)
            self.assertTrue(torch.equal(x,scores(7)))
            self.assertEqual(history,[(3,2,3)+(4,)*i for i in range(6)]+[(4,)])
            self.assertEqual([h.counts[k] for k in ('eligible','accepted_drafts','bonus','correction',
                              'rejected_suffix','ordinary_requests')],[a+2,a,int(a==5),int(a<5),5-a,1])
            self.assertEqual(h.counts['eligible'],h.counts['changed']+h.counts['unchanged'])
            r.sample(x,r.batch)
            self.assertEqual(history[7],(3,2,3))
            h.detach()
            self.assertFalse(h.bound() or h.stop_slots)
            self.assertNotIn('apply_sampling_params',vars(r.sampler))

    def test_crossings_distinguish_ties_old_leader_and_rejected_rows(self):
        from dcatpfi_tools.effect_distribution import Row
        r=Run(0)
        h=attach(r)
        a=h.algorithm
        # Use exactly representable updates to isolate the observation rule.
        row=Row('check',5,1,(1,))
        for raw,picks,inc,expected in [
            ([10,9],[0],[1],(0,1,0)),([10,9],[1],[2],(1,0,0)),
            ([10,10],[1],[1],(0,0,1)),([10,9],[1],[1],(0,0,0)),
            ([10,9,8],[1,2],[2,3],(1,0,0)),([10,9],[0,1],[1,.5],(0,1,0))]:
            x=scores(1)
            x[0,:len(raw)]=torch.tensor(raw)
            a._ranked=lambda *args:(torch.tensor(picks),torch.tensor(inc))
            marks={}
            a.apply(x,[row],detail=marks)
            self.assertEqual(tuple(marks[0][4:7]),expected)
        a._ranked=lambda raw,live,row,*args:(torch.tensor([1]),torch.tensor([2. if row.position>4 else .5]))
        r.sample(scores(7),r.batch)
        self.assertIsNone(h.reason)
        self.assertEqual(h.counts['overtook_leader'],0)
        self.assertEqual(h.counts['unreturned_changed'],5)
        h.detach()

    def test_positions_survive_owners_changing_and_bound_retention(self):
        r=Run(local=[2])
        h=attach(r)
        r.sample(scores(7),r.batch)
        r.sample(scores(7),r.batch)
        report=h.positions.report()
        self.assertEqual(report['replayed'],3)
        self.assertEqual(report['conflicts'],0)
        point,=report['requests'].values()
        self.assertEqual((point['first'],point['rows'],point['verified']),(5,3,3))
        self.assertEqual([x&0x78 for x in bytes.fromhex(point['bits'])],[24,24,72])
        r.batch_sharder.local=[0]
        for i in range(20):
            rid='id-'+str(i)
            st=r.sampler.req_states
            del st.req_id_to_index[st.index_to_req_id[0]]
            st.index_to_req_id[0]=r.batch.req_ids[1]=rid
            st.req_id_to_index[rid]=0
            register(r)
            r.sample(scores(7),r.batch)
        self.assertIsNone(h.reason)
        self.assertEqual(h.positions.report()['omitted'],5)
        self.assertEqual(h.counts['eligible'],26)
        self.assertEqual(len(h.positions.samples),16)
        h.detach()

    def test_native_polled_completion_does_not_steal_or_double_count(self):
        r=Run()
        kv=r.kv_connector
        received=[]
        def collect(done):
            received.append(done)
            return NS(finished_recving={'a'})
        kv._get_transfer_results=collect
        kv.post_forward=lambda finished_req_ids,defer_finalize=False:kv._get_transfer_results(finished_req_ids)
        h=attach(r,kv=True)
        kv.pre_forward()
        kv.post_forward({'b'})
        self.assertEqual(received,[{'b'}])
        out=h.transfer.report()
        self.assertEqual(out['finished_receiving'],1)
        r.sample(scores(7),r.batch)
        self.assertTrue(set(out['completion_ids'])<=h.positions.samples.keys())
        h.detach()
        self.assertIs(kv._get_transfer_results,collect)

    def test_empty_or_reordered_local_shards(self):
        r=Run(local=[])
        h=attach(r)
        for slots in ([],[0],[2],[0,2]):
            r.batch_sharder.local=slots
            r.sample(scores(7),r.batch)
        self.assertIsNone(h.reason)
        self.assertEqual([h.counts[k] for k in ('eligible','empty_shard','verify_requests')],[8,1,2])
        h.detach()

    def test_real_prefix_must_follow_native_drafts_and_valid_slot(self):
        for key,code in [('bad_prefix','EFFECT_SAMPLE_PREFIX'),('dup','EFFECT_DUPLICATE_CHUNK'),
                         ('pos','EFFECT_POSITION'),('draft','EFFECT_DRAFT_ID')]:
            r=Run()
            h=attach(r)
            setattr(r,key,dict(pos=6,draft=[3]+[W]*5).get(key,True))
            r.sample(scores(7),r.batch)
            self.assertEqual(h.reason,code)
            self.assertEqual(h.counts['eligible'],0)
            h.detach()

    def test_no_drafts_from_prefill_or_placeholder(self):
        r=Run(0)
        r.pos=2
        r.sampler.req_states.total_len.gpu[2]=3
        r.draft=[3]+[-1]*5
        r.partial=True
        h=attach(r)
        r.sample(scores(7),r.batch)
        self.assertIsNone(h.reason)
        self.assertEqual(h.counts['partial_requests'],1)
        self.assertEqual(h.counts['eligible'],1)
        self.assertEqual(h.counts['accepted_drafts'],0)
        h.detach()

    def test_no_unsupported_decode_contract(self):
        for flag in ('use_block_verification','enable_adaptive_verification','watermark_key'):
            r=Run()
            setattr(r.rejection_sampler,flag,True)
            with self.assertRaisesRegex(ValueError,'DECODING_MODE'):
                attach(r)
            self.assertNotIn('sample',vars(r))

    def test_transfer_drain_is_not_a_remote_read_proof(self):
        r=Run()
        h=attach(r,kv=True)
        kv=r.kv_connector
        kv.pre_forward()
        kv.post_forward(set(),defer_finalize=True)
        with self.assertRaisesRegex(ValueError,'TRANSFER_PENDING'):
            h.detach()
        kv.finalize_step()
        for k,val in [('_held_results',[1]),('_has_pending_transfers',True),
                      ('_last_taker',1),('_pending_load_kwargs',{}),('_poll_error',Exception())]:
            setattr(kv,k,val)
            with self.assertRaisesRegex(ValueError,'TRANSFER_'):
                h.detach()
            delattr(kv,k)
        self.assertEqual(kv.waits,1)
        out=h.transfer.report()
        self.assertFalse(out['remote_read_verified'])
        self.assertEqual(out['finished_receiving'],1)
        self.assertNotIn('never-serialize',str(out))
        h.detach()
        self.assertNotIn('finalize_step',vars(kv))

    def test_both_entries_tp4_with_idle_ranks(self):
        c=rpc.Control()
        self.addCleanup(c.doCleanups)
        c.setUp()
        c.native=rpc.Native(groups=((3,1,0,2),))
        for w in c.native.workers:
            w.model_runner=Run(local={1:[0],2:[2]}.get(w.rank,[]))
            w.vllm_config.speculative_config=SPEC
            w.vllm_config.kv_transfer_config=NS(kv_connector='MooncakeConnector',kv_role='kv_both')
        for name in NAMES:
            for reg in (False,True):
                start=c.run_cli('enable',name,registry=True) if reg else c.run_cli('inject '+name)
                for w in c.native.workers:
                    r=w.model_runner
                    register(r)
                    r.kv_connector.pre_forward()
                    r.sample(scores(7),r.batch)
                    r.kv_connector.post_forward(set())
                query=c.run_cli('status',name,registry=True) if reg else c.run_cli('query '+name)
                self.assertEqual(query['generation'],start['generation'])
                self.assertEqual(len(query['workers']),4)
                for x in query['workers']:
                    self.assertIsNone(x['sampling_error'])
                    self.assertEqual(x['sampling']['target'],'apply_sampling_params')
                    self.assertEqual(x['transfer']['finalized_steps'],1)
                self.assertEqual(sum(w['counters'].get('eligible',0) for w in query['workers']),4)
                off=c.run_cli('disable',name,registry=True) if reg else c.run_cli('clean '+name)
                self.assertEqual(off['phase'],'clean')
                self.assertTrue(all(w['pending']==0 and not w['attached'] for w in off['workers']))

    def controls(self):
        c=rpc.Control()
        self.addCleanup(c.doCleanups)
        c.setUp()
        c.native=rpc.Native(groups=((0,1,2,3),))
        for w in c.native.workers:
            w.model_runner=Run()
            w.vllm_config.speculative_config=SPEC
            w.vllm_config.kv_transfer_config=NS(kv_connector='MooncakeConnector',kv_role='kv_both')
        return c

    def test_quiesce_busy_and_same_generation_retry(self):
        from unittest.mock import patch
        c=self.controls()
        name=NAMES[0]
        for issue in ('transfer','deferred','frame'):
            start=c.run_cli('inject '+name)
            slot=c.native.workers[2]
            kv=slot.model_runner.kv_connector
            hook=slot._dcat_effect_state.hook
            if issue=='transfer':
                kv._has_pending_transfers=True
            elif issue=='frame':
                hook.pending=1
            else:
                kv.pre_forward()
                kv.post_forward(set(),True)
            with patch.object(rpc.client.time,'sleep'):
                failed=c.run_cli('disable',name,registry=True,code=4)
            self.assertEqual(failed['reason'][0]['rank'],2)
            self.assertEqual(failed['generation'],start['generation'])
            self.assertTrue(failed['retry_same_generation'])
            now=c.run_cli('query '+name)
            self.assertEqual(now['phase'],'stopping')
            self.assertTrue(all(w['attached'] and w['stopped'] for w in now['workers']))
            for w in c.native.workers:
                r=w.model_runner
                register(r)
                r.sample(scores(7),r.batch)
                self.assertFalse(w._dcat_effect_state.hook.counts['changed'])
                self.assertTrue(torch.equal(r.sampler.seen,scores(1)))
            c.run_cli('inject '+name,code=4)
            if issue=='transfer':
                kv._has_pending_transfers=False
            elif issue=='frame':
                hook.pending=0
            else:
                kv.finalize_step()
            done=c.run_cli('clean '+name)
            self.assertEqual(done['generation'],start['generation'])
            self.assertTrue(all(not w['attached'] and not w['pending'] for w in done['workers']))
            self.assertEqual(c.run_cli('clean '+name)['phase'],'clean')

    def test_long_drain_queries_only_and_first_idle_does_not_sleep(self):
        from unittest.mock import patch
        c=self.controls()
        name=NAMES[2]
        c.run_cli('inject '+name)
        hook=c.native.workers[2]._dcat_effect_state.hook
        hook.pending=1
        waits=[]
        def tick(delay):
            waits.append(delay)
            if len(waits)==17:
                hook.pending=0
        with patch.object(rpc.client.time,'sleep',side_effect=tick):
            self.assertEqual(c.run_cli('clean '+name)['phase'],'clean')
        self.assertEqual(len(waits),17)
        self.assertEqual([m['action'] for m in c.native.calls][-19:],
                         ['quiesce']+['query']*17+['clean'])
        c.run_cli('inject '+name)
        with patch.object(rpc.client.time,'sleep',side_effect=AssertionError):
            self.assertEqual(c.run_cli('clean '+name)['phase'],'clean')

    def test_finish_inside_one_clean_and_stale_fence(self):
        from unittest.mock import patch
        c=self.controls()
        name=NAMES[2]
        c.run_cli('inject '+name)
        kv=c.native.workers[2].model_runner.kv_connector
        kv.pre_forward()
        kv.post_forward(set(),True)
        def settle(_):
            self.assertTrue(all(w._dcat_effect_state.hook.stopped for w in c.native.workers))
            kv.finalize_step()
        with patch.object(rpc.client.time,'sleep',side_effect=settle):
            done=c.run_cli('clean '+name)
        self.assertEqual(kv.waits,1)
        self.assertEqual(done['phase'],'clean')
        stale=[m for m in c.native.calls if m['action'] in ('clean','quiesce')]
        self.assertEqual(len(stale),2)
        c.run_cli('inject '+name)
        for w in c.native.workers:
            for m in stale:
                self.assertFalse(c.native.call(w,m)['ok'])
            self.assertFalse(w._dcat_effect_state.hook.stopped)
        c.run_cli('clean '+name)

    def test_incomplete_receipt_and_late_native_busy_do_not_resume_modification(self):
        c=self.controls()
        name=NAMES[0]
        c.run_cli('inject '+name)
        native=c.native
        def incomplete(port,msg=None):
            reply=native(port,msg)
            if msg and msg['action']=='quiesce':
                del reply['results'][2]
            return reply
        c.native=incomplete
        refused=c.run_cli('clean '+name,code=4)
        self.assertEqual(refused['missing'],['2'])
        self.assertEqual(len(refused['workers']),3)
        self.assertEqual(native.calls[-1]['action'],'quiesce')
        kv=native.workers[2].model_runner.kv_connector
        def late(port,msg=None):
            if msg and msg['action']=='clean':
                kv._has_pending_transfers=True
            return native(port,msg)
        c.native=late
        refused=c.run_cli('clean '+name,code=4)
        self.assertTrue(refused['retry_same_generation'])
        self.assertEqual(refused['workers'][2]['reason'],'EFFECT_TRANSFER_PENDING')
        self.assertEqual(c.run_cli('query '+name)['phase'],'stopping')
        self.assertTrue(all(w.get('stopped') for w in refused['workers']))
        kv._has_pending_transfers=False
        c.native=native
        c.run_cli('clean '+name)


    def test_field_join_same_request_and_no_borrowed_completion(self):
        from tools.service_validation.effect_join import merge
        from copy import deepcopy
        import hashlib
        c=self.controls()
        name=NAMES[0]
        start=c.run_cli('inject '+name)
        for w in c.native.workers:
            r=w.model_runner
            register(r)
            r.kv_connector.pre_forward()
            r.sample(scores(7),r.batch)
            r.kv_connector.post_forward(set())
        cycle=[start,c.run_cli('query '+name),c.run_cli('clean '+name),c.run_cli('query '+name)]
        def req(label,first,n):
            rid=hashlib.sha256(label.encode()).hexdigest()[:24]
            return dict(request=rid,body_length=0,finish_reason='length',
                        engine=dict(request=rid,first=first,committed=n,source_ref='test'),
                        remote=dict(request=rid,completed=True,generation=start['generation'],
                                    tokens=128,source_ref='test'))
        facts=dict(ordered_tp=[0,1,2,3],generation=start['generation'],effect=name,level='high',
                   alias='model',connector='MooncakeConnector',role='kv_both',
                   attempts=[req('a',5,2),req('b',3,1)])
        case=merge(cycle,facts)
        # Legacy receipts prove returned positions and cleanup, but raw I/O,
        # attempt identity and the winning per-position trace are absent.
        self.assertEqual(case['joint_requests'],0)
        self.assertIn('ATTEMPT_UNCONFIRMED',case['trials'][0]['unconfirmed'])
        self.assertEqual(case['trials'][0]['committed'],2)
        self.assertEqual(case['trials'][0]['returned'],3)
        self.assertEqual(case['trials'][0]['corrected'],0)
        self.assertEqual(case['trials'][0]['counts_at'],'returned_prefix_only')
        self.assertIsNone(case['trials'][0]['stages'])
        facts['attempts'][0]['remote']['tokens']=0
        self.assertEqual(merge(cycle,facts)['joint_requests'],0)
        facts['attempts'][0]['remote']=facts['attempts'][1]['remote']
        with self.assertRaisesRegex(ValueError,'REMOTE_SOURCE'):
            merge(cycle,facts)
        for slot,key,val in ((0,'tp',[0,1]),(1,'boot','different'),(2,'attached',True),(3,'pending',1)):
            bad=deepcopy(cycle)
            bad[slot]['workers'][2][key]=val
            with self.assertRaisesRegex(ValueError,'IDENTITY|IN_FLIGHT'):
                merge(bad,facts)


class OptionalBoundary(unittest.TestCase):
    def test_visible_target_without_inner_sample_or_optional_kv_observer(self):
        from dcatpfi_tools.effect_worker import _create
        worker=rpc.Native().workers[0]
        r=worker.model_runner=Run(2)
        worker.vllm_config.speculative_config=SPEC
        worker.vllm_config.kv_transfer_config=NS(kv_connector='MooncakeConnector',kv_role='kv_both')
        r.sampler.sample=None
        r.kv_connector.finalize_step=None
        h=_create(worker,NAMES[0],'high',{},'generation')
        h.attach()
        register(r)
        x=scores(7)
        r.sample(x,r.batch)
        self.assertIsNone(h.reason)
        self.assertTrue(torch.equal(x,scores(7)))
        self.assertEqual([h.counts[k] for k in ('eligible','accepted_drafts','rejected_suffix')],[4,2,3])
        t=h.transfer.report()
        self.assertEqual((t['lifecycle'],t['missing']),('unverified','finalize_step'))
        self.assertIsNone(t['pending'])
        self.assertFalse(t['remote_read_verified'])
        self.assertNotIn('pre_forward',vars(r.kv_connector))
        self.assertNotIn('post_forward',vars(r.kv_connector))
        h.pending=1
        with self.assertRaisesRegex(ValueError,'EFFECT_BUSY'):
            h.detach()
        h.pending=0
        h.detach()
        self.assertFalse(h.bound())

    def test_missing_observation_never_substitutes_for_verification_or_scores(self):
        r=Run()
        r.rejection_sampler._verify=None
        with self.assertRaisesRegex(ValueError,'EFFECT_VERIFY_INTERFACE'):
            attach(r,kv=True)
        r=Run()
        r.sampler.sample=None
        r.sampler.apply_sampling_params=None
        with self.assertRaisesRegex(ValueError,'EFFECT_NO_VISIBLE_SAMPLER'):
            attach(r,kv=True)

    def test_stop_overlay_preserves_conditional_history(self):
        from dcatpfi_tools.effect_sampling import _with_stops, Row
        row=Row('a',4,3,(6,),channel='body',proposed=True,retry=True)
        y=_with_stops(row,NS(stop_token_ids=[2],min_tokens=3,max_tokens=7),[7],W,2)
        self.assertEqual((y.reserved,y.termination,y.remaining),((2,7),(),5))
        self.assertEqual((y.channel,y.proposed,y.retry,y.tail),('body',True,True,(6,)))
