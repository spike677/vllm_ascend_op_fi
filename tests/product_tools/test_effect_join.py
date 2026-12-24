"""Run the development verifier with actual Worker RPC doubles, never with remote KV."""
from copy import deepcopy
import hashlib
import unittest
from unittest.mock import patch

import test_effect_muse as fx
from tools.service_validation.effect_join import merge


def fixture(t,mode='replicated',*,retry=False,accepted=2,linear=None):
    m=fx.Muse()
    t.addCleanup(m.doCleanups)
    c=m.controls()
    name=fx.NAMES[0]
    ranks=[0,1,2,3]
    local={0:[0],2:[2]}
    if mode=='overlap':
        local[3]=[2]
    for w in c.native.workers:
        slots=None if mode=='replicated' else local.get(w.rank,[])
        if linear:
            from test_effect_linear import Linear
            w.model_runner=Linear('mtp',linear,accepted=accepted,local=slots)
            w.vllm_config.speculative_config=w.model_runner.spec
        else:
            w.model_runner=fx.Run(accepted,slots)
    start=c.run_cli('inject '+name)
    for w in c.native.workers:
        run=w.model_runner
        fx.register(run)
        kv=run.kv_connector
        kv.pre_forward()
        run.sample(fx.scores((linear or 5)+2),run.batch)
        if mode=='replay':
            run.sample(fx.scores(7),run.batch)
        kv.post_forward(set())
    active=c.run_cli('query '+name)
    if retry:
        bridge=c.native.workers[2].model_runner.kv_connector
        bridge._held_results=['waiting']
        with patch.object(fx.rpc.client.time,'sleep'):
            failed=c.run_cli('disable',name,registry=True,code=4)
        t.assertTrue(failed['retry_same_generation'])
        stopped=c.run_cli('query '+name)
        t.assertTrue(all(w['stopped'] and w['attached'] for w in stopped['workers']))
        for w in c.native.workers:
            r=w.model_runner
            r.sample(fx.scores(7),r.batch)
        again=c.run_cli('query '+name)
        t.assertEqual([w['counters'] for w in active['workers']],[w['counters'] for w in again['workers']])
        bridge._held_results.clear()
    cycle=[start,active,c.run_cli('clean '+name),c.run_cli('query '+name)]
    boots={w['rank']:w['boot'] for w in start['workers']}
    key=start['generation']
    def row(label,first,committed,slot):
        rid=hashlib.sha256(label.encode()).hexdigest()[:24]
        scope=dict(instance=[boots[r] for r in ranks],request=rid,generation=key,role='target',
                   lifetime=1,residence=1,attempt=1,slot=slot)
        main=slot==2
        count=accepted+1 if main else 1
        engine=dict(request=rid,first=first,committed=committed,scheduled=count,source_ref='engine',
                    scope=deepcopy(scope),local_prefix=0,used_end=2,recomputed=[])
        call=dict(sequence=2,first=first,drafts=(linear or 5) if main else 0,returned=count,
                  rejected=(linear or 5)-accepted if main else 0,replay=False,
                  members=ranks if mode=='replicated' else [slot])
        trace=dict(source_ref='mapping',receipt=active['receipt'],scope=deepcopy(scope),calls=[call])
        blocks=[dict(block=['D',1,'kv',layer,11],span=[0,2],expected_bytes=64) for layer in ('l0','l1')]
        remote=dict(request=rid,generation=key,scope=deepcopy(scope),completed=True,completed_seq=1,
                    transport='store',pending=0,failed=False,tokens=2,source_ref='raw-sdk',
                    descriptors=blocks,raw_results=[64,64])
        return dict(request=rid,scope=scope,engine=engine,remote=remote,sampling=trace,
                    body_length=0,finish_reason='length')
    return cycle,dict(schema='effect-joint.2',alias='model',ordered_tp=ranks,generation=key,effect=name,level='high',
                      connector='MooncakeConnector',role='kv_both',
                      cache=dict(domain='D',transport='store',mode='sync',instance=[boots[r] for r in ranks],
                                 generation=key,connector='MooncakeConnector',role='kv_both',
                                 return_unit='bytes',source_ref='cache-axis',
                                 sdk_ref='test-contract',invalidated=[],lanes=[['kv','l0'],['kv','l1']]),
                      attempts=[row('a',5,min(2,accepted+1),2),row('b',3,1,0)])


class Joint(unittest.TestCase):
    def test_independent_launch_axis_not_algorithm_name(self):
        for limit in (1,8):
            cycle,facts=fixture(self,linear=limit,accepted=0)
            with self.assertRaisesRegex(ValueError,'DRAFT_ROUTE'):
                merge(cycle,facts)
            facts['verification']=dict(num_speculative_tokens=limit,source_ref='native-launch')
            self.assertEqual(merge(cycle,facts)['joint_requests'],1)
            facts['verification']['num_speculative_tokens']=limit+1
            with self.assertRaisesRegex(ValueError,'DRAFT_ROUTE'):
                merge(cycle,facts)

    def test_modes_and_same_generation_retry(self):
        for mode in ('replicated','owner','overlap','replay'):
            with self.subTest(mode=mode):
                cycle,facts=fixture(self,mode,retry=mode=='owner')
                verdict=merge(cycle,facts)
                self.assertFalse(verdict['qualified'])
                self.assertEqual(verdict['joint_requests'],int(mode in ('replicated','owner')))
                a,b=verdict['trials']
                self.assertFalse(b['joint'])
                self.assertEqual((a['returned'],a['committed'],a['body_length']),(3,2,0))
                if mode in ('replicated','owner'):
                    self.assertEqual(a['corrected'],0)
                    self.assertTrue(set(a['joint_positions'])<={5,6} and a['joint_positions'])
                else:
                    self.assertIsNone(a['corrected'])
                    reason='DUPLICATE_SHARD' if mode=='overlap' else 'ATTEMPT_REPLAY'
                    self.assertIn(reason,a['unconfirmed'])

    def test_prefix_lengths(self):
        for accepted in range(6):
            cycle,facts=fixture(self,accepted=accepted)
            engine=facts['attempts'][0]['engine']
            engine['committed']=accepted+1
            result=merge(cycle,facts)['trials'][0]
            self.assertEqual((result['accepted'],result['bonus'],result['corrected']),
                             (accepted,int(accepted==5),int(accepted<5)))
            self.assertNotIn('DRAFT_PREFIX',result['unconfirmed'])
            engine['committed']=0
            self.assertFalse(merge(cycle,facts)['joint_requests'])

    def test_shared_invalidation_is_order_independent(self):
        cycle,facts=fixture(self)
        good,other=facts['attempts']
        other['remote']['invalidated']=[other['remote']['descriptors'][1]['block']]
        for order in ([good,other],[other,good]):
            facts['attempts']=order
            verdict=merge(cycle,facts)
            self.assertFalse(verdict['joint_requests'])
            self.assertTrue(all('INVALIDATED_BLOCK' in t['unconfirmed'] for t in verdict['trials']))
        other['remote']['invalidated']=[['D',0,'kv','l1',11]]
        self.assertEqual(merge(cycle,facts)['joint_requests'],1)
        other['remote']['raw_results']=[64,-1]
        self.assertFalse(merge(cycle,facts)['joint_requests'])

    def test_store_contracts(self):
        cycle,facts=fixture(self)
        for raw in ([64,32],[64],[],[64,64,64],[64,0],[64,-1],[0,0]):
            f=deepcopy(facts)
            f['attempts'][0]['remote']['raw_results']=raw
            self.assertEqual(merge(cycle,f)['joint_requests'],0)
        good=facts['attempts'][0]
        facts['cache'].update(return_unit='status',success_status=0)
        for a in facts['attempts']:
            a['remote']['raw_results']=[0,0]
        self.assertFalse(merge(cycle,facts)['joint_requests'])
        for a in facts['attempts']:
            for d in a['remote']['descriptors']:
                d.update(read_bytes=64,length_ref='transport')
        self.assertEqual(merge(cycle,facts)['joint_requests'],1)
        good['engine']['recomputed']=[[0,1],[0,1]]
        self.assertFalse(merge(cycle,facts)['joint_requests'])
        good['remote']['tokens']=1
        self.assertEqual(merge(cycle,facts)['joint_requests'],1)
        good['engine']['recomputed'].append([1,2])
        self.assertFalse(merge(cycle,facts)['joint_requests'])

    def test_attempt_identity_and_temporal_order(self):
        cycle,facts=fixture(self)
        for record in ('engine','remote','sampling'):
            for field,value in dict(instance=['old']*4,generation='old',role='assistant',
                                    request='old',slot=7,lifetime=2,attempt=2,residence=2).items():
                f=deepcopy(facts)
                f['attempts'][0][record]['scope'][field]=value
                self.assertFalse(merge(cycle,f)['joint_requests'],(record,field))
        for field,value in dict(first=6,members=[1],sequence=1,drafts=3,rejected=2,replay=True).items():
            f=deepcopy(facts)
            f['attempts'][0]['sampling']['calls'][0][field]=value
            self.assertFalse(merge(cycle,f)['joint_requests'],field)
        for key,value in dict(tokens=0,failed=True,pending=1,completed=False,completed_seq=7).items():
            f=deepcopy(facts)
            f['attempts'][0]['remote'][key]=value
            self.assertFalse(merge(cycle,f)['joint_requests'],key)

    def test_async_receipts_and_instance(self):
        cycle,facts=fixture(self)
        facts['cache']['mode']='async'
        a=facts['attempts'][0]
        for ranks in (None,[],[0],[0,1,2,3,3]):
            a['remote']['receivers']=ranks
            self.assertFalse(merge(cycle,facts)['joint_requests'])
        a['remote']['receivers']=facts['ordered_tp']
        self.assertEqual(merge(cycle,facts)['joint_requests'],1)
        facts['cache']['instance']=['other']*4
        self.assertFalse(merge(cycle,facts)['joint_requests'])

    def test_pd_both_ends(self):
        cycle,facts=fixture(self)
        for transport in ('pull','push'):
            f=deepcopy(facts)
            f['cache']['transport']=transport
            r=f['attempts'][0]['remote']
            r.update(transport=transport,transfer_id='T')
            self.assertFalse(merge(cycle,f)['joint_requests'])
            r['peer']=dict(transfer_id='T',source_ref='sender',scope=r['scope'],completed=True,bytes=[64,64])
            self.assertEqual(merge(cycle,f)['joint_requests'],1)
            r['peer']['transfer_id']='other'
            self.assertFalse(merge(cycle,f)['joint_requests'])

    def test_missing_replica_and_stale_source(self):
        cycle,facts=fixture(self)
        bad=deepcopy(cycle)
        for receipt in bad[1:]:
            w=receipt['workers'][3]
            p=w['sampling']['positions']
            p['requests'].pop(facts['attempts'][0]['request'])
            w['counters']['eligible']-=3
        verdict=merge(bad,facts)
        self.assertFalse(verdict['joint_requests'])
        self.assertIn('MISSING_REPLICA',verdict['trials'][0]['unconfirmed'])
        for receipt in bad[1:]:
            receipt['workers'][3]['sampling']['batch_sharder']=True
        with self.assertRaisesRegex(ValueError,'MIXED_SAMPLING'):
            merge(bad,facts)
        cycle[-1]['workers'][2]['boot']='different'
        with self.assertRaisesRegex(ValueError,'IDENTITY'):
            merge(cycle,facts)
