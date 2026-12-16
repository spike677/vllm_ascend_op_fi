"""No-device control cases for the extra measurement, not evidence of an injection."""
import copy
import json
import unittest

from index_archive52 import read_samples, terminal
from index_review52 import digest
from service_trial21 import SHARED, INDEX_WHEEL, REVIEWED, catalogue, plan, V41


def identity():
    return [dict(rank=i,tp=[0,1],ep=[0,1],boot=str(i)*32,software=dict(sha256='c'*64,
                 loaded={'fault_injection/b3/service_index_measure.py':'d'*64}),
                 runtime=dict(max_model_len=2048,max_batched_tokens=2048,runner='v1',
                              model_role='index_query'),measure=True,profile='v41-tp2-ep2',
                 eager=True,prefix=False,plugin=True,async_scheduling=False,
                 capacity=8,hardware='Ascend910B4') for i in (0,1)]


class ArchiveCheck(unittest.TestCase):
    def test_pair_is_a_narrower_scope_on_the_same_measured_wheel(self):
        from index_run52 import constrain,protocol,verify_plan
        doc=dict(scope='isolated-development',targets={k:{'0':k,'1':k} for k in REVIEWED})
        plan=protocol(True)
        self.assertEqual(constrain(doc,plan)['targets'],{SHARED:doc['targets'][SHARED]})
        self.assertIs(constrain(doc,protocol(False)),doc)
        build={'sha256':INDEX_WHEEL}
        self.assertTrue(verify_plan(plan,build,model='v41',operation='multi-measure',flag='isolated'))
        for bad in (dict(plan,targets=[]),dict(plan,targets=sorted(REVIEWED)),dict(plan,series='x'),
                    dict(plan,targets=[SHARED,SHARED]),dict(plan,wheel='0'*64)):
            with self.assertRaises(ValueError):
                constrain(doc,bad)
        with self.assertRaises(ValueError):
            verify_plan(plan,build,model='v41',operation='multi',flag='isolated')
        with self.assertRaises(ValueError):
            constrain(dict(doc,targets={SHARED:{}}),plan)

    def test_shared_wave_is_one_unmodified_long_prompt_with_distinct_peers(self):
        from index_run52 import series_batches,answer_length
        seed=[list(range(30+10*i,94+10*i-i%3)) for i in range(8)]
        old=series_batches(seed,True,False)
        pair=series_batches(seed,True,True)
        self.assertEqual([s[4] for s in pair],[s[0] for s in old])
        self.assertEqual(len(pair[4][4]),1536)
        for i,batch in enumerate(pair):
            self.assertEqual(len(set(map(tuple,batch))),8)
            self.assertLessEqual(sum(map(len,batch)),2048)
            self.assertEqual(answer_length(i,True),1)
        self.assertEqual(answer_length(4,False),4)
        with self.assertRaises(ValueError):
            series_batches(seed,False,True)
        with self.assertRaises(ValueError):
            series_batches(seed[:7],True,True)

    def test_peer_and_control_drift_do_not_prove_long_row_effect(self):
        from index_archive52 import target_deltas
        tokens=dict(off=[[0],[1]],on=[[0],[2]],restored=[[0],[1]])
        changed=['qmm_codes','qmm_scales','qmm_output']
        q=dict(choice=0,changed=changed,post_clean=[],terminal=True,
               selected=dict(set_changed=False,sorted_out=True),
               off_again=dict(mla_ids_changed=False,raw_changed=False),
               trigger_eligible=True,same_batch=True)
        f=target_deltas(q,tokens,shared=True)
        self.assertTrue(f['paired_codes_and_scale_delta'] and f['order_filtered'])
        self.assertFalse(f['token_delta'] or f['mla_result'] or f['topk_set_changed'])
        self.assertTrue(target_deltas(dict(q,choice=1),tokens,shared=True)['token_delta'])
        for patch in (dict(trigger_eligible=False),dict(same_batch=False),
                      dict(post_clean=['qmm_scales']),dict(changed=['qmm_codes']),
                      dict(changed=['qmm_scales']),dict(terminal=False)):
            f=target_deltas(dict(q,**patch),tokens,shared=True)
            self.assertFalse(f['paired_codes_and_scale_delta'])
        self.assertEqual(target_deltas(dict(choice=0),tokens,shared=True),
                         dict(token_delta=False,off_token_delta=False))

    def test_only_nine_projection_witnesses_never_all_installed(self):
        pin,model,site=V41
        build=dict(sha256=INDEX_WHEEL)
        profile=dict(model='v41',operation='multi-measure')
        begin=dict(image=pin,model=model,devices_used=True,phase='RUNNING',qualification_granted=False)
        denied=dict(reason='ValueError SERVICE_READ_ONLY')
        selected=dict(denied,site=site,ownership=dict(layout='replicated',heads=[0,32]),
                      method='SqueezeV1',witness='f'*64,replica={'sha256':'a'*64})
        entries={n:dict(reason='DENIED',discovery={str(i):copy.deepcopy(selected if n in REVIEWED else denied)
                        for i in (0,1)}) for n in catalogue(build)}
        report=dict(identity=identity(),exit_code=0,active_key=None,sites=entries,inflight=0,
                    qualification_granted=False)
        self.assertEqual(set(plan(report,begin,build,profile)['targets']),REVIEWED)
        self.assertEqual(len(entries),20)
        other=next(iter(set(entries)-REVIEWED))
        entries[other]['discovery']['0']['permit']='wrong'
        with self.assertRaisesRegex(ValueError,'UNSCOPED_INDEX'):
            plan(report,begin,build,profile)
        del entries[other]['discovery']['0']['permit']
        entries[SHARED]['discovery']['1']['replica']['sha256']='9'*64
        with self.assertRaisesRegex(ValueError,'REPLICA_DRIFT'):
            plan(report,begin,build,profile)

    def test_no_missing_counters_after_last_standard_request(self):
        group=identity()
        key=dict(name=SHARED,owner='x')
        def rpt(i):
            return dict(persistent_writes=0,batches={'2-multi':i},
                        attempts=dict(attempts=i,consumed=i,hits=i,failed=0,skips=0),
                        missing=0,rejected=0,first_failure=None,membership_sha256=str(i)*64)
        def state(i):
            return dict(service='a',identity=group,active_key=key,inflight=0,exit_code=0,
                        ranks=[dict(rank=n,ok=True,value=dict(owner='x',report=rpt(i),trace=dict(failed=None),
                              recipe=dict(name=SHARED))) for n in (0,1)])
        views={'index-on-initial':state(1)}
        views.update({f'index-on-{i}-status':state(i+2) for i in range(6)})
        def replay():
            return terminal(views.__getitem__,'',rpt(1),key,1,group,'a')
        last,waves=replay()
        self.assertEqual(last,rpt(7))
        self.assertEqual(len(waves),6)
        for field,value in [('service','bad'),('inflight',1),('active_key',None),('ranks',[])]:
            views['index-on-3-status']=dict(state(5),**{field:value})
            with self.assertRaises(ValueError):
                replay()
        views['index-on-3-status']=state(4)
        with self.assertRaisesRegex(ValueError,'CONSUMPTION'):
            replay()

    def test_rank_boot_and_step_cannot_be_substituted(self):
        workers=identity()
        layout=dict(index_source_layer_ids=[1,2],kv_source_layer_ids=[1,2],
                    compress_ratios=[0,2,1,1],index_topk=512)
        raw={}
        for i,w in enumerate(workers):
            folder=f'device/index-rank-{i}/'
            header=dict(rank=i,tp=w['tp'],ep=w['ep'],boot=w['boot'],site=V41[2],
                        software='c'*64,topology=digest(layout),layout=layout)
            row=dict(variant=SHARED,worker_step=1,layer=1,choice=0,slot=0,rank=i,case=0,phase='off',
                     prefix='f'*64,members=['f'*64],software='c'*64,topology=digest(layout),
                     deployment='d'*64,ratio=2,topk=512)
            raw[folder+'binding.json']=json.dumps(header)
            raw[folder+'00001.json']=json.dumps([row])
        def replay():
            return read_samples(raw,{k:digest(v) for k,v in raw.items()},workers,'d'*64)
        self.assertEqual(len(replay()[0]),2)
        for k,bad in [('worker_step',2),('deployment','9'*64),('rank',0),('ratio',1)]:
            raw[folder+'00001.json']=json.dumps([dict(row,**{k:bad})])
            with self.assertRaisesRegex(ValueError,'INDEX_IDENTITY'):
                replay()
        raw[folder+'00001.json']=json.dumps([row])
        raw[folder+'binding.json']=json.dumps(dict(header,boot=workers[0]['boot']))
        with self.assertRaisesRegex(ValueError,'INDEX_BINDING'):
            replay()
