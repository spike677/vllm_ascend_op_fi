"""Isolated CLI/registry, body visibility and real-I/O evidence boundaries."""
import unittest
from copy import deepcopy
import hashlib
import torch
from dcatpfi_tools.effect_distribution import Row, _key
from dcatpfi_tools.effect_channels import SCRIPTS
from tools.service_validation import effect_store_review as store, effect_body_review as body
import test_effect_join as base
import test_effect_muse as muse
from test_effect_channels import Tokens, batch
from test_effect_sampling import register


def paired(t):
    cycle,facts=base.fixture(t)
    for i,a in enumerate(facts['attempts']):
        p=dict(scope=deepcopy(a['scope']),receipt=cycle[1]['receipt'],category='neutral_zh')
        for k,words in (('baseline','春天晴'),('active','天气。天气。天气。' if not i else ''),('after','春天晴')):
            rid=hashlib.sha256((str(i)+k).encode()).hexdigest()[:24] if k!='active' else a['request']
            p[k]=dict(content=words,finish_reason='length' if k=='active' else 'stop',
                      source_ref='public-'+k,request=rid,input_sha256=str(i)*64,params_sha256='a'*64)
        a['body_length']=len(p['active']['content'])
        a['api']=p
    return cycle,facts


def control():
    s=dict(injected=False,domain='D',instance=['boot1','boot2'],configuration='d'*64)
    def put(seq,results,after):
        return dict(keys=['k0','k1'],scope=s,request='cold',attempt=seq,sequence=seq,
                    layout=[dict(store_key='k'+str(i),lane=['kv','l'+str(i)],span=[0,128],
                                 expected_bytes=4096) for i in range(2)],
                    source_ref='put-trace',task_finished=True,put_end=[v==0 for v in results],
                    before=0,target=128,after=after,raw_results=results)
    cache=dict(transport='store',domain='D',role='kv_both',lanes=[['kv','l0'],['kv','l1']],
               put_unit='status',put_success_status=0,put_sdk_ref='put-contract',
               return_unit='bytes',sdk_ref='read-contract',invalidated=[])
    blocks=[dict(block=['D',1,'kv','l'+str(i),13],store_key='k'+str(i),
                 span=[0,128],expected_bytes=4096) for i in range(2)]
    read=dict(request='warm',scope=s,
              engine=dict(request='warm',scope=s,recomputed=[],local_prefix=0,used_end=128,
                          first=132,source_ref='retained-inputs'),
              remote=dict(scope=s,request='warm',source_ref='sdk-results',
                          descriptors=blocks,raw_results=[4096,4096],transport='store',
                          tokens=128,completed=True,completed_seq=3,pending=0,failed=False))
    return dict(schema='effect-store-control.1',scope=s,cache=cache,reads=[read],
                cold=dict(request='cold',scope=s,source_ref='cold-log',hit_tokens=0),
                puts=[put(1,[0,-800],0),put(2,[0,0],128)])


class CPUReview(unittest.TestCase):
    def test_original_configuration_and_scripts(self):
        t=Tokens()
        width=len(t.parts)
        m=muse.Muse()
        self.addCleanup(m.doCleanups)
        c=m.controls()
        number=next(i for i in range(4,30) if _key(Row('a',i+2,9,()))%100<6)
        ids=t.seq('to=user<|message|>')+t.seq('甲')*number
        for worker in c.native.workers:
            worker.model_runner=batch(t,ids,local=(2,) if worker.rank==2 else ())
            worker.vllm_config.model_config.get_vocab_size=lambda:width
        for name in SCRIPTS:
            self.assertEqual(c.run_cli('show '+name)['configured'][name],'high')
            for registry in (False,True):
                start=c.run_cli('enable',name,registry=True) if registry else c.run_cli('inject '+name)
                x=torch.zeros(7,width)
                x[:,:8]=-30.
                x[:,t.ids['乙']]=2.
                for worker in c.native.workers:
                    r=worker.model_runner
                    register(r)
                    r.kv_connector.pre_forward()
                    r.sample(x,r.batch)
                    r.kv_connector.post_forward(set())
                result=c.run_cli('status',name,registry=True) if registry else c.run_cli('query '+name)
                self.assertEqual(result['generation'],start['generation'])
                self.assertEqual(result['workers'][2]['pool']['strategy'],SCRIPTS[name])
                self.assertEqual([w['counters'].get('changed',0) for w in result['workers']],[0,0,1,0])
                one=result['workers'][2]['sampling']['positions']['requests']
                point,=one.values()
                self.assertEqual(point['channels']['body'],1)
                self.assertEqual(point['changed'],1)
                self.assertEqual(point['selected'],0)  # supplied correction was not the boosted word
                off=c.run_cli('disable',name,registry=True) if registry else c.run_cli('clean '+name)
                self.assertEqual(off['phase'],'clean')
                self.assertTrue(all(not w['attached'] and w['pending']==0 for w in off['workers']))

    def test_prefix_committed_visible_and_empty(self):
        cycle,facts=paired(self)
        v=body.visible(cycle,facts)
        self.assertEqual((v['attempts'],v['empty'],v['truncated'],v['text_candidates']),(2,1,2,1))
        self.assertEqual((v['candidate_fraction_all'],v['candidate_fraction_nonempty']),(.5,1.))
        trial=v['trials'][0]
        self.assertIsNone(trial['visible_positions'])
        self.assertEqual(trial['runner_and_engine']['runner']['rows'],3)
        self.assertEqual(trial['runner_and_engine']['committed']['rows'],2)
        self.assertEqual(trial['runner_and_engine']['committed']['prefix']['unknown']['rows'],2)
        self.assertEqual(trial['runner_and_engine']['trimmed'],1)
        pair=facts['attempts'][0]['api']
        pair.update(final_channels=['tool','body'],parser_ref='simulated')
        self.assertEqual(body.visible(cycle,facts)['trials'][0]['visible_positions']['rows'],1)
        pair['category']='intentional_repeat'
        self.assertIsNone(body.visible(cycle,facts)['trials'][0]['text_candidate'])
        pair['active']['params_sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'PAIR_MISMATCH'):
            body.visible(cycle,facts)

    def test_not_cross_channel_or_generation(self):
        cycle,facts=paired(self)
        rid=facts['attempts'][0]['request']
        for receipt in cycle[1:]:
            info=receipt['workers'][1]['sampling']['positions']['requests'][rid]
            info['channel_bits']='0b'+info['channel_bits'][2:]
            info['channels'].update(unknown=2,body=1)
        with self.assertRaisesRegex(ValueError,'PREFIX_'):
            body.visible(cycle,facts)
        cycle,facts=paired(self)
        facts['attempts'][0]['api']['scope']['attempt']=99
        with self.assertRaisesRegex(ValueError,'API_SCOPE'):
            body.visible(cycle,facts)

    def test_language_and_loops(self):
        v=body.body(dict(content='春あまり한국어ЖЖ犇曌瑶',finish_reason='stop'))
        self.assertEqual(v['scripts'],dict(kana=3,hangul=3,cyrillic=2))
        self.assertEqual((v['tier3'],v['tier2']),(2,1))
        self.assertEqual(body.loops('，，，，，，')['times'],0)
        self.assertEqual(body.loops('ABC'*6)['times'],6)
        self.assertEqual(body.loops('朝花夕拾'*5)['width'],4)

    def test_put_finish_vs_key_result(self):
        raw=control()
        ok=store.report(raw)
        self.assertTrue(all(p['task_finished'] for p in ok['put_trace']))
        self.assertEqual([p['saved_offset'] for p in ok['put_trace']],[0,128])
        self.assertEqual([p['all_put_end'] for p in ok['put_trace']],[False,True])
        self.assertEqual(ok['verified_reads'],1)
        raw['puts'].pop()
        self.assertEqual(store.report(raw)['verified_reads'],0)
        raw['puts'][0]['after']=128
        self.assertIn('ADVANCED_ON_FAILURE',store.report(raw)['write_issues'])

    def test_warm_key_and_lane_must_match(self):
        raw=control()
        a,b=raw['reads'][0]['remote']['descriptors']
        a['store_key'],b['store_key']=b['store_key'],a['store_key']
        self.assertIn('READ_LAYOUT_MISMATCH',store.report(raw)['read_trace'][0]['unconfirmed'])
        raw=control()
        raw['puts'][1]['layout'][0]['expected_bytes']=2048
        self.assertIn('PUT_LAYOUT_DRIFT',store.report(raw)['write_issues'])
        raw=control()
        del raw['puts'][1]['layout']
        self.assertIn('PUT_LAYOUT_UNKNOWN',store.report(raw)['write_issues'])
        raw=control()
        raw['reads']*=2
        with self.assertRaisesRegex(ValueError,'READ_IDENTITY'):
            store.report(raw)

    def test_no_remote_shortcut(self):
        for field,value in [('raw_results',[0,0]),('raw_results',[4096]),
                            ('raw_results',[4096,1]),('pending',1),('completed_seq',2)]:
            data=control()
            data['reads'][0]['remote'][field]=value
            self.assertEqual(store.report(data)['verified_reads'],0)
        data=control()
        data['reads'][0]['engine']['recomputed']=[[0,128]]
        self.assertEqual(store.report(data)['verified_reads'],0)
        data=control()
        data['cache']['invalidated']=[['D',1,'kv','l1',13]]
        self.assertEqual(store.report(data)['verified_reads'],0)
        data=control()
        data['puts'][1]['raw_results']=[0]
        self.assertIn('PUT_RESULT_COUNT',store.report(data)['write_issues'])
        data=control()
        data['scope']['injected']=True
        with self.assertRaisesRegex(ValueError,'STORE_SCOPE'):
            store.report(data)
