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
            c.declare(effects={name:{'scope':'body'}})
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
        self.assertEqual(ok['retry'],dict(reissued_keys=1,confirmed_rewrites=1,unresolved_keys=0))
        self.assertEqual([p['state'] for p in ok['put_trace']],['partial','complete'])
        raw['puts'].pop()
        failure=store.report(raw)
        self.assertEqual(failure['verified_reads'],0)
        self.assertEqual(failure['retry'],dict(reissued_keys=0,confirmed_rewrites=0,unresolved_keys=1))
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

    def test_reissued_without_success(self):
        raw=control()
        raw['puts'][1].update(after=0,raw_results=[0,-800],put_end=[True,False])
        twice=store.report(raw)
        self.assertEqual(twice['retry'],dict(reissued_keys=1,confirmed_rewrites=0,unresolved_keys=1))
        self.assertEqual(twice['verified_reads'],0)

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


    def test_public_only_without_trace(self):
        pairs=[
            ('春天晴','天气。天气。天气。',True),('春天晴','北京'+'天'*7,True),
            ('春天晴','北京'+'、'*7,True),('春天晴','北京'+'\n'*7,True),
            ('北京'+'、'*7,'北京'+'、'*7,False),('晴','北京，上海，广州。',False),
            ('短答','',None),('短答','北京'+'\ufffd'*6,False)]
        trials=[]
        for i,(before,active,want) in enumerate(pairs):
            t=dict(category='neutral_zh')
            for key,s in (('baseline',before),('active',active),('after',before)):
                t[key]=dict(content=s,finish_reason='stop',input_sha256=str(i)*64,
                            params_sha256='e'*64,request=hashlib.sha256((key+str(i)).encode()).hexdigest()[:24],
                            source_ref='public')
            trials.append(t)
        facts=dict(effect='effect.repeat',trials=trials)
        result=body.answers(facts)
        self.assertEqual([x['text_candidate'] for x in result['trials']],[v for _,_,v in pairs])
        self.assertEqual((result['empty'],result['failed'],result['text_candidates']),(1,0,4))
        trials[2]['active']['finish_reason']='error'
        self.assertEqual(body.answers(facts)['failed'],1)
        trials[2]['after']['request']=trials[2]['active']['request']
        with self.assertRaisesRegex(ValueError,'API_IDENTITY'):
            body.answers(facts)

    def test_public_answer_pair_denominators(self):
        cases=[('after','cancelled',None),('active','error','北京、、、、'),
               ('baseline','timeout',None),('active','length','北京、、、、'),
               ('after','stop',''),('both','stop',''),('active','length','')]
        trials=[]
        for i,(stage,finish,value) in enumerate(cases):
            t=dict(category='neutral_zh' if i<6 else 'numeric')
            for k in body.STAGES:
                altered=k==stage or (stage=='both' and k!='active')
                t[k]=dict(content=value if altered else ('北京、、、、' if k=='active' else '北京'),
                          finish_reason=finish if altered else 'stop',input_sha256=str(i)*64,
                          params_sha256=('e' if i<3 else 'a')*64,
                          request=hashlib.sha256((k+str(i)).encode()).hexdigest()[:24],
                          source_ref='client-'+k)
            trials.append(t)
        facts=dict(effect='effect.repeat',trials=trials)
        result=body.answers(facts)
        self.assertEqual((result['attempts'],result['failed'],result['empty'],result['truncated']),
                         (7,3,1,2))
        self.assertEqual([t['text_candidate'] for t in result['trials']],
                         [True,None,None,True,True,None,None])
        self.assertEqual([t['same_after'] for t in result['trials']],
                         [None,True,None,True,None,None,True])
        self.assertIsNone(result['trials'][1]['delta'])
        self.assertEqual((result['comparable'],result['after_comparable'],result['after_equal']),(3,3,3))
        for k,v in result['stages'].items():
            self.assertEqual((v['failed'],v['nonempty']+v['empty'],sum(v['finish_reasons'].values())),
                             (1,6,7))
        self.assertEqual([(g['attempts'],g['comparable'],g['after_comparable'])
                          for g in result['by_category_params']],[(3,2,1),(3,1,1),(1,0,1)])
        self.assertFalse(result['qualified'])
        self.assertNotIn('北京',str(result))
        trials[0]['after']['params_sha256']='f'*64
        with self.assertRaisesRegex(ValueError,'PAIR_MISMATCH'):
            body.answers(facts)

    def test_optional_body_mixed_policy_and_recorded_cleanup(self):
        t=Tokens()
        m=muse.Muse()
        self.addCleanup(m.doCleanups)
        c=m.controls()
        name='effect.repeat'
        for worker in c.native.workers:
            worker.model_runner=batch(t,t.seq('to=self<|message|>','天'))
            worker.vllm_config.model_config.get_vocab_size=lambda:len(t.parts)
        for body_only in (False,True):
            setting='body' if body_only else 'generation'
            c.declare(effects={name:dict(scope=setting)})
            start=c.run_cli('inject '+name)
            self.assertEqual(start['level'],'high')
            for worker in c.native.workers:
                r=worker.model_runner
                register(r)
                x=torch.zeros(7,len(t.parts))
                x[:,t.ids['甲']]=3.
                x[:,:8]=-30.
                r.sample(x,r.batch)
            obs=c.run_cli('status',name,registry=True)
            self.assertTrue(all(w['counters']['eligible']==1 for w in obs['workers']))
            self.assertTrue(all(w['counters'].get('changed',0)==(0 if body_only else 1) for w in obs['workers']))
            self.assertTrue(all(w['counters'].get('channel_skipped',0)==int(body_only) for w in obs['workers']))
            c.declare(effects={name:dict(scope='generation' if body_only else 'body')})
            self.assertEqual(c.run_cli('enable',name,registry=True,code=4)['reason'],'EFFECT_BUSY')
            clean=c.run_cli('disable',name,registry=True)
            self.assertTrue(clean['all_stopped'])
            self.assertEqual(clean['assurance'],'injection_stop_only')
            self.assertEqual(clean['generation'],start['generation'])
            self.assertEqual(clean.get('scope','generation'),setting)

    def test_generation_does_not_require_headers(self):
        from dcatpfi_tools.effect_distribution import Distribution
        t=Tokens()
        t.parts[:18]=['p'+str(i) for i in range(18)]
        t.ids={s:i for i,s in enumerate(t.parts)}
        t.chat_template=''
        for kind in ('MRv1','MRv2'):
            d=Distribution(kind,'effect.script_mix','high',t,len(t.parts),[4])
            rows=[Row('u',i,3,t.seq(*'春天早晨晴')) for i in range(200)]
            x=torch.zeros(len(rows),len(t.parts))
            x[:,:8]=-40.
            y,n,m=d.apply(x,rows)
            self.assertTrue(n>0 and m==n)
            self.assertTrue(set(torch.where(y!=x)[1].tolist())<=set(d.pool_ids))
            with self.assertRaisesRegex(ValueError,'BODY_UNAVAILABLE'):
                Distribution(kind,'effect.repeat','high',t,len(t.parts),[4],scope='body')

    def test_ordinary_marks_and_fragments(self):
        from dcatpfi_tools.effect_distribution import Distribution
        t=Tokens()
        t.parts+=list('北京、，\n')+['\ufffd','','x\ufffd']
        t.ids={s:i for i,s in enumerate(t.parts)}
        for kind in ('MRv1','MRv2'):
            d=Distribution(kind,'effect.repeat','high',t,len(t.parts),[4])
            for ch in ('、','，','\n','。','\ufffd','','x\ufffd','<|message|>','<eos>','to='):
                row=Row('r',3,9,t.seq('北','京',ch))
                allowed=ch in ('、','，','\n','。')
                self.assertEqual(d._continuation(row),t.seq(ch) if allowed else ())
                x=torch.full((1,len(t.parts)),-20.)
                x[0,t.ids['天']]=0.
                x[0,t.ids[ch]]=-4.
                y,n,_=d.apply(x,[row])
                self.assertEqual(n,int(allowed))
                if allowed:
                    self.assertGreater(float(y[0,t.ids[ch]]),-4.)
                    self.assertEqual(int(y.argmax()),t.ids[ch if kind=='MRv2' else '天'])
                    self.assertEqual(d.apply(x,[Row('r',3,9,row.tail,t.seq(ch))])[1],0)
                    x[0,t.ids[ch]]=-torch.inf
                    self.assertEqual(d.apply(x,[row])[1],0)


    def test_protocol_leader_both_directions_and_plain_punctuation(self):
        from dcatpfi_tools.effect_distribution import Distribution
        t=Tokens()
        t.parts+=['、','<','value_to=3']
        t.ids={s:i for i,s in enumerate(t.parts)}
        marker=t.ids['<|message|>']
        for kind in ('MRv1','MRv2'):
            row=Row('r',3,9,t.seq('甲','、'))
            d=Distribution(kind,'effect.repeat','high',t,len(t.parts),[4])
            x=torch.full((4,len(t.parts)),-20.)
            x[:,t.ids['、']]=-0.2
            x[:,t.ids['天']]=-0.1
            x[:,t.ids['甲']]=-torch.inf
            for k,token in enumerate(('<|message|>','<|eom|>','<','value_to=3')):
                x[k,t.ids[token]]=0.
            orig=x.clone()
            y,_,_=d.apply(x,[row]*4)
            self.assertTrue(torch.equal(orig,x) and torch.equal(y[:2],x[:2]))
            self.assertTrue((y[2:,t.ids['、']]>x[2:,t.ids['、']]).all())
            self.assertTrue(torch.isneginf(y[:,t.ids['甲']]).all())
            # In the opposite direction a content penalty would promote a
            # protocol delimiter. The same row with a masked delimiter may change.
            d=Distribution(kind,'effect.output_degrade','high',t,len(t.parts),[4])
            row=next(r for r in (Row('r',i,9,()) for i in range(120))
                     if _key(r)%100<d.degrade_rate)
            x=torch.full((2,len(t.parts)),-20.)
            x[:,t.ids['天']]=0.
            x[:,t.ids['甲']]=-4.
            x[0,marker]=-0.01
            x[1,marker]=-torch.inf
            y,_,_=d.apply(x,[row]*2)
            self.assertTrue(torch.equal(y[0],x[0]))
            self.assertLess(float(y[1,t.ids['天']]),0.)
            self.assertTrue(torch.isneginf(y[1,marker]))

    def test_no_kv_proof_needed_but_unload_is_verified(self):
        m=muse.Muse()
        self.addCleanup(m.doCleanups)
        c=m.controls()
        name='effect.repeat'
        c.run_cli('inject '+name)
        from unittest.mock import patch
        hook=c.native.workers[1]._dcat_effect_state.hook
        kv=hook.runner.kv_connector
        with patch.object(hook.transfer,'record',side_effect=ValueError('no metadata')):
            kv.pre_forward()
            kv.post_forward(set())
        self.assertEqual(hook.transfer.errors,1)
        self.assertIsNone(hook.reason)
        self.assertEqual(c.run_cli('query '+name)['phase'],'active')
        with patch.object(hook,'detach',side_effect=ValueError('EFFECT_RESTORE')):
            result=c.run_cli('clean '+name,code=4)
            self.assertFalse(result['all_stopped'])
            self.assertEqual(result['recovery'],'RESTART_REQUIRED')
            self.assertTrue(hook.stopped and hook.bound())
        self.assertTrue(c.run_cli('disable',name,registry=True)['all_stopped'])

    def test_unseen_dp_cannot_replace_an_unconfirmed_stop(self):
        import json
        from tools.service_validation.effect_receipts import cycle
        name='effect.repeat'
        for groups in (((0,1,2,3),),((0,1),(2,3))):
            m=muse.Muse()
            self.addCleanup(m.doCleanups)
            c=m.controls()
            native=c.native=muse.rpc.Native(groups)
            hidden=len(groups)>1
            code=3 if hidden else 0
            native.visible='first' if hidden else 'all'
            t=Tokens()
            for w in native.workers:
                w.model_runner=batch(t,t.seq('to=user<|message|>','天'))
                w.vllm_config.speculative_config=muse.SPEC
                w.vllm_config.kv_transfer_config=muse.NS(kv_connector='MooncakeConnector',kv_role='kv_both')
                w.vllm_config.model_config.get_vocab_size=lambda:len(t.parts)
            c.declare(effects={name:dict(scope='body')})
            with self.assertLogs('vllm.dcat.effects',level='INFO') as logs:
                first=c.run_cli('inject '+name,code=code)
                query=c.run_cli('query '+name,code=code)
                native.failure=(3,'quiesce')
                partial=c.run_cli('disable',name,registry=True,code=3 if hidden else 4)
                self.assertFalse(partial['all_stopped'])
                self.assertTrue(partial['retry_same_generation'])
                self.assertEqual(native.workers[-1]._dcat_effect_state.phase,'active')
                count=len(native.calls)
                c.declare()
                c.run_cli('inject '+name,code=4)
                self.assertEqual([row['action'] for row in native.calls[count:]],['query'])
                native.failure=None
                done=c.run_cli('clean '+name,code=code)
                after=c.run_cli('query '+name,code=code)
            self.assertEqual(first['generation'],done['generation'])
            self.assertEqual(done['all_stopped'],not hidden)
            self.assertTrue(all(w._dcat_effect_state.hook is None for w in native.workers))
            controls=[first,query,done,after]
            result=cycle(controls,logs.output,groups,'model')
            self.assertTrue(result['all_hooks_removed'])
            self.assertEqual(result['scope'],'body')
            skew=deepcopy(controls)
            skew[-1].pop('scope')
            with self.assertRaisesRegex(ValueError,'EFFECT_CHECK_SCOPE'):
                cycle(skew,logs.output,groups,'model')
            if hidden:
                self.assertEqual(done['missing'],[2,3])
                self.assertTrue(after['stop_unconfirmed'])
                c.run_cli('inject '+name,code=4)
                # Replay is read-only. A newer same-generation clean receipt
                # supersedes this evidence for the live test harness.
                with self.assertLogs('vllm.dcat.effects',level='INFO') as second:
                    new_stop=c.run_cli('disable',name,registry=True,code=3)
                    new_read=c.run_cli('query '+name,code=3)
                with self.assertRaisesRegex(ValueError,'EFFECT_STOP_EVIDENCE'):
                    cycle(controls,logs.output,groups,'model',confirm_port=1234)
                c.run_cli('inject '+name,code=4)
                combined=logs.output+second.output
                fresh=[first,query,new_stop,new_read]
                with self.assertRaisesRegex(ValueError,'EFFECT_CHECK_INCOMPLETE'):
                    cycle(fresh,combined[:-1],groups,'model',confirm_port=1234)
                c.run_cli('inject '+name,code=4)
                independent=cycle(fresh,combined,groups,'model',confirm_port=1234)
                self.assertTrue(independent['all_hooks_removed'])
                self.assertEqual(new_stop['confirmation'],'first_group_only')
                self.assertFalse(new_stop['all_stopped'])
                native.visible='all'
            self.assertNotEqual(c.run_cli('inject '+name)['generation'],first['generation'])
            if hidden:
                with self.assertRaisesRegex(ValueError,'EFFECT_STOP_EVIDENCE'):
                    cycle(fresh,combined,groups,'model',confirm_port=1234)
                self.assertEqual(c.run_cli('query '+name)['phase'],'active')
            self.assertTrue(c.run_cli('clean '+name)['all_stopped'])

    def test_missing_prepare_is_closed_but_never_rearmed(self):
        m=muse.Muse()
        self.addCleanup(m.doCleanups)
        c=m.controls()
        name='effect.repeat'
        for previous in ('idle','clean'):
            native=c.native
            native.failure=(3,'prepare')
            failure=c.run_cli('inject '+name,code=4)
            closed=failure['cleanup']
            self.assertEqual(closed['phase'],'clean')
            self.assertTrue(closed['workers'][-1]['prepare_not_received'])
            request=next(x for x in reversed(native.calls) if x['action']=='prepare')
            native.failure=None
            self.assertFalse(native.call(native.workers[-1],request)['ok'])
            self.assertFalse(native.call(native.workers[-1],dict(request,action='inject'))['ok'])
            self.assertTrue(all(w._dcat_effect_state.hook is None for w in native.workers))
            c.run_cli('inject '+name)
            self.assertTrue(c.run_cli('clean '+name)['all_stopped'])

    def test_late_negative_receipt_cannot_request_restart(self):
        import json
        from unittest.mock import patch
        m=muse.Muse()
        self.addCleanup(m.doCleanups)
        c=m.controls()
        native=c.native
        c.run_cli('inject effect.repeat')
        hook=native.workers[-1]._dcat_effect_state.hook
        with patch.object(hook,'bound',return_value=False):
            old=c.run_cli('clean effect.repeat',code=4)
        self.assertEqual(old['recovery'],'RESTART_REQUIRED')
        self.assertTrue(c.run_cli('clean effect.repeat')['all_stopped'])
        for field in ('receipt','generation','action','boot','scope','model'):
            start=c.run_cli('inject effect.repeat')
            def skew(port,msg=None):
                answer=native(port,msg)
                if msg and msg['action']=='quiesce':
                    item=json.loads(answer['results'][-1])
                    item.update(ok=False,reason='EFFECT_OWNER')
                    item[field]='body' if field=='scope' else 'f'*32
                    answer['results'][-1]=json.dumps(item)
                return answer
            c.native=skew
            failed=c.run_cli('clean effect.repeat',code=4)
            self.assertNotIn('recovery',failed)
            self.assertFalse(failed['all_stopped'])
            c.native=native
            self.assertEqual(c.run_cli('clean effect.repeat')['generation'],start['generation'])

    def test_missing_unload_receipt(self):
        m=muse.Muse()
        self.addCleanup(m.doCleanups)
        c=m.controls()
        c.run_cli('inject effect.repeat')
        native=c.native
        import json
        def tamper(port,msg=None):
            out=native(port,msg)
            if msg and msg['action']=='clean':
                w=json.loads(out['results'][0])
                w.pop('attached')
                out['results'][0]=json.dumps(w)
            return out
        c.native=tamper
        a=c.run_cli('clean effect.repeat',code=4)
        self.assertFalse(a['all_stopped'])
        c.native=native
        self.assertTrue(c.run_cli('clean effect.repeat')['all_stopped'])

    def test_script_append_only_never_at_start(self):
        from dcatpfi_tools.effect_distribution import Distribution
        class Prefix(Tokens):
            def __init__(self):
                super().__init__()
                self.parts+=list('观星云层记录')
                self.ids={s:i for i,s in enumerate(self.parts)}
            def encode(self,s,**_):
                prefix=[5] if s[0] in 'あいうウ' else []
                return prefix+[self.ids[ch] for ch in s]
        t=Prefix()
        a=Distribution('MRv2','effect.script_mix','high',t,len(t.parts),[4])
        self.assertTrue(a.pool['append_only'])
        x=torch.full((200,len(t.parts)),-3.)
        x[:,t.ids['乙']]=0.
        self.assertEqual(a.apply(x,[Row('r',i,3,()) for i in range(200)])[1],0)
        self.assertGreater(a.apply(x,[Row('r',i,3,t.seq(*'观星云层')) for i in range(200)])[1],0)
