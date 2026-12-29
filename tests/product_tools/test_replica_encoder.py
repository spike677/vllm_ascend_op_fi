"""Offline image cache controls for the two supported replica shapes."""
from dataclasses import replace
import unittest

from fault_injection.b3.service_catalogue import PATCH_CAST
from replica_cycle import visual_cycle
from test_replica_cycle import Q,V,sample


def visual_sample(model,action='disable',outcome='applied',prefix=True,*,members=None):
    ctx,census,boots,trace=sample(members if members is not None else (Q if model=='q4' else V),action,outcome)
    census['prefix']=prefix
    ctx=replace(ctx,prefix=prefix)
    for phase in ('drained',outcome):
        for e in trace[phase]:
            if not prefix and phase==outcome:
                del e['prefix_reset']
            counts=dict(reader_links=0,cached=0,num_embeds_by_hash=0,request_cached_ids=0,freeable=0,freed=0)
            if model=='q4':
                counts.update(request_hash_refs=0)
            e.update(model=model,name=PATCH_CAST,external_encoder=False,encoder_invalidated=phase==outcome,
                     encoder=dict(counts=counts,capacity=16,free=16,freeable=16))
            for w in e['workers']:
                keys=(('encoder_outputs',) if model=='q4' else
                      ('encoder_cache','tmp_encoder_cache','cpu_encoder_cache','cached',
                       '_pending_encoder_cache_copies'))
                w.update(name=PATCH_CAST,encoder=dict(caches=dict.fromkeys(keys,0)))
                if model=='q4':
                    w['encoder']['request_inputs']=0
    return ctx,census,boots,trace


def check(model,args,outcome='applied'):
    return visual_cycle(*args,model=model,name=PATCH_CAST,outcome=outcome)


class Encoder(unittest.TestCase):
    def test_dedicated_worker_cache_uses_unanimous_startup_runner(self):
        from dcatpfi_tools.service_dedicated import PairedControl
        c = PairedControl.__new__(PairedControl)
        c.v41 = True
        c.members = tuple(r for team in V for r in team)
        c.identity = [dict(rank=r, runtime=dict(runner='v2')) for r in c.members]
        rows = [dict(rank=r, encoder=dict(caches=dict(encoder_outputs=0), request_inputs=0))
                for r in c.members]
        self.assertTrue(all(c.cache_ready(r, empty=True) for r in rows))
        rows[-1]['encoder']['caches']['encoder_outputs'] = 1
        self.assertTrue(all(c.cache_ready(r) for r in rows))
        self.assertFalse(all(c.cache_ready(r, empty=True) for r in rows))
        for bad in [dict(request_inputs=0),dict(caches=dict(encoder_outputs=0)),
                    dict(caches=dict(encoder_outputs=False),request_inputs=0),
                    dict(caches=dict(encoder_outputs=0),request_inputs=1)]:
            self.assertFalse(c.cache_ready(dict(encoder=bad)))
        for bad in ['v1','unknown',None]:
            c.identity[-1]['runtime']['runner'] = bad
            self.assertFalse(c.cache_ready(rows[0]))
        for member in c.identity:
            member['runtime']['runner'] = 'v1'
        self.assertFalse(c.cache_ready(rows[0]))
        old = visual_sample('v41')[3]['drained'][0]['workers'][0]
        self.assertTrue(c.cache_ready(old))
        old['encoder']['caches']['_pending_encoder_cache_copies'] = 1
        self.assertFalse(c.cache_ready(old))
        old['encoder']['caches']['_pending_encoder_cache_copies'] = 0
        c.identity.pop()
        self.assertFalse(c.cache_ready(old))

    def test_separate_from_kv_and_reordered_worker_responses(self):
        for model,n in (('q4',2),('v41',8)):
            for prefix in (True,False):
                for action,outcome in [('enable','applied'),('disable','applied'),('enable','rolled_back')]:
                    args=visual_sample(model,action,outcome,prefix)
                    result=check(model,args,outcome)
                    self.assertEqual(result['encoder_workers'],{0:n,1:n})
                    self.assertFalse(result['processor_reset_proven'] or result['resume_allowed'])
                    del args[3][outcome][0]['workers'][0]['encoder']
                    with self.assertRaisesRegex(ValueError,'ENCODER_WORKER'):
                        check(model,args,outcome)

    def test_second_pool_and_rank_require_independent_proof(self):
        for model in ('q4','v41'):
            for key,bad in [('external_encoder',True),('encoder_invalidated',False),('name','other')]:
                args=visual_sample(model)
                args[3]['applied'][0][key]=bad
                with self.assertRaisesRegex(ValueError,'ENCODER_UNPROVEN'):
                    check(model,args)
            args=visual_sample(model)
            e=args[3]['applied'][0]
            self.assertEqual(e['engine'],1)
            e['encoder']['counts']['cached']=1
            with self.assertRaisesRegex(ValueError,'SCHEDULER_STALE'):
                check(model,args)
            args=visual_sample(model)
            e=args[3]['applied'][0]
            e['encoder'].update(capacity=1,free=True,freeable=1)
            with self.assertRaisesRegex(ValueError,'ENCODER_SCHEDULER'):
                check(model,args)
            for key in e['workers'][0]['encoder']['caches']:
                args=visual_sample(model,prefix=False)
                args[3]['applied'][0]['workers'][0]['encoder']['caches'][key]=1
                with self.assertRaisesRegex(ValueError,'WORKER_STALE'):
                    check(model,args)

    def test_cross_engine_and_recycled_operation(self):
        for model in ('q4','v41'):
            args=visual_sample(model)
            first,second=args[3]['applied']
            first['workers'][0]=second['workers'][0]
            with self.assertRaisesRegex(ValueError,'WORKER_IDENTITY'):
                check(model,args)
            args=visual_sample(model)
            args[3]['applied'][0]['workers'][0]['generation']-=1
            with self.assertRaisesRegex(ValueError,'STALE_TRANSITION'):
                check(model,args)
            args=visual_sample(model)
            args[3]['applied'][0]['workers'][0]['name']='other'
            with self.assertRaisesRegex(ValueError,'ENCODER_WORKER'):
                check(model,args)
