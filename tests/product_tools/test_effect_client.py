"""Exercise both installed entry points through an in-memory native RPC double."""
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from dcatpfi_tools import effect_client as client, service_entry
from dcatpfi_tools.effect_worker import EffectWorker, PROTOCOL
from dcatpfi_tools.records import section
from test_effect_sampling import Tokenizer, V1, W, scores


class Native:
    def __init__(self, groups=((3,1),)):
        self.workers = []
        self.groups = groups
        self.failure = None
        self.drop = None
        self.last = []
        self.visible = 'all'
        self.calls = []
        ordered = sum(groups,())
        self.module = NS()
        for e, tp in enumerate(groups):
            for i, rank in enumerate(tp):
                dp = [group[i] for group in groups]
                worker = EffectWorker()
                worker.model_runner = V1()
                worker.model_runner.tokenizer = Tokenizer()
                worker.rank = rank
                worker.vllm_config = NS(model_config=NS(seed=9,served_model_name='model',
                    get_vocab_size=lambda: W,hf_text_config=NS(eos_token_id=[7])),
                    parallel_config=NS(pipeline_parallel_size=1, tensor_parallel_size=len(tp),
                    data_parallel_size=len(groups),data_parallel_rank=e))
                def group(members, rank=rank):
                    return NS(rank=rank,world_size=len(members),ranks=list(members),
                              rank_in_group=members.index(rank))
                worker.observed = [group(ordered),group(tp),group(dp)]
                self.workers.append(worker)

    def call(self,w,msg):
        world,tp,dp = w.observed
        self.module.get_world_group=lambda:world
        self.module.get_tp_group=lambda:tp
        self.module.get_dp_group=lambda:dp
        with patch.dict(sys.modules,{'vllm.distributed.parallel_state':self.module}):
            return w.dcat_effect(json.dumps(msg))

    def __call__(self,port,msg=None):
        assert port==1234
        if msg is None:
            return {'data':[{'id':'model'}]}
        self.calls.append(msg.copy())
        rows=[]
        for w in self.workers:
            if (w.rank,msg['action'])==self.failure:
                rows.append(dict(protocol=PROTOCOL,ok=False,reason='REFUSED'))
            else:
                rows.append(self.call(w,msg))
        self.last=rows
        if self.drop==msg['action']:
            raise TimeoutError('test interruption')
        if self.visible=='first':
            rows=rows[:len(self.groups[0])]
        return dict(results=[json.dumps(r) for r in rows])


class Control(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        home=Path(t.name)
        self.config=home/client._CONFIG
        self.config.parent.mkdir(parents=True)
        self.declare()
        for ctx in (patch.object(Path,'home',return_value=home),
                    patch.dict(os.environ,{'VLLM_SERVER_DEV_MODE':'1'},clear=True)):
            ctx.start()
            self.addCleanup(ctx.stop)
        self.native=Native()

    def declare(self,**kw):
        self.config.write_text(json.dumps(dict(default=dict(port=1234,model='model'),**kw)))

    def run_cli(self,*argv,code=0,registry=False):
        out=io.StringIO()
        with redirect_stdout(out), patch.object(client,'_request',self.native), patch.object(
            sys,'argv',['test',*argv]):
            status=service_entry.run(registry)
        self.assertEqual(status,code,out.getvalue()[:300])
        return json.loads(out.getvalue())

    def test_both_entries_and_all_normal_effects(self):
        self.assertEqual(self.run_cli('list')['configured'],dict.fromkeys(client.NAMES,'high'))
        for name in client.NAMES:
            a=self.run_cli('inject '+name)
            self.assertEqual(a['phase'],'active')
            self.assertEqual(a['level'],'high')
            gen=a['generation']
            self.assertEqual(self.run_cli('enable',section(name),registry=True)['generation'],gen)
            for w in self.native.workers:
                x=scores()
                if name==client.NAMES[3]:
                    x[:,7]=-3.  # End marker safely below the competing band.
                w.model_runner._sample(x)
            q=self.run_cli('status',name,registry=True)
            self.assertTrue(q['same_operation'])
            for r in q['workers']:
                self.assertEqual(r['counters']['changed'],2)
                self.assertEqual(r['counters']['calls'],1)
            self.assertEqual(self.run_cli('disable',name,registry=True)['phase'],'clean')
            q=self.run_cli('clean '+name)
            self.assertEqual(q['generation'],gen)
            for w in self.native.workers:
                self.assertEqual(w.model_runner._sample(scores()).tolist(),[0,0])

    def test_termination_guard_and_generation_defaults(self):
        name=client.NAMES[3]
        for w in self.native.workers:
            m=w.vllm_config.model_config
            m.try_get_generation_config=lambda:dict(eos_token_id=8)
            m.override_generation_config=dict(eos_token_id=[9])
        self.run_cli('inject '+name)
        for w in self.native.workers:
            w.model_runner._sample(scores())
        for r in self.run_cli('status',name,registry=True)['workers']:
            self.assertEqual(r['eos_guard'],[7,8,9])
            self.assertEqual(r['counters']['changed'],0)
            self.assertEqual(r['counters']['end_guard'],2)
        self.assertEqual(self.run_cli('clean '+name)['phase'],'clean')

    def test_nan_explicit_and_clean_switch_both_directions(self):
        from test_effect_nan import DiagnosticRunner
        self.assertNotIn('effect.nan',self.run_cli('list')['configured'])
        with patch.dict(os.environ,{'VLLM_COMPUTE_NANS_IN_LOGITS':'1'}):
            for w in self.native.workers:
                w.model_runner=DiagnosticRunner()
                w.model_runner.tokenizer=Tokenizer()
            self.run_cli('inject effect.nan')
            for w in self.native.workers:
                r=w.model_runner
                from test_effect_sampling import register
                register(r)
                r.sample(scores(),r.batch)
            result=self.run_cli('status','effect.nan',registry=True)
            for row in result['workers']:
                self.assertEqual(row['counters']['native_nans'],2)
            self.run_cli('disable','effect.nan',registry=True)
            self.run_cli('inject effect.repeat')
            self.run_cli('clean effect.repeat')
            self.run_cli('inject effect.nan')
            self.run_cli('clean effect.nan')
            self.assertTrue(all(w._dcat_effect_state.hook is None for w in self.native.workers))

    def test_nan_optional_statistics(self):
        from test_effect_nan import DiagnosticRunner
        from test_effect_sampling import register
        with patch.dict(os.environ,{'VLLM_COMPUTE_NANS_IN_LOGITS':'0'}):
            for w in self.native.workers:
                w.model_runner=DiagnosticRunner()
                w.model_runner.sampler.compute_nans=False
                w.model_runner.tokenizer=Tokenizer()
            a=self.run_cli('inject effect.nan')
            self.assertTrue(all(w['nan_observation']['decision']=='unobserved' for w in a['workers']))
            for w in self.native.workers:
                r=w.model_runner
                register(r)
                r.sample(scores(),r.batch)
            for row in self.run_cli('query effect.nan')['workers']:
                self.assertEqual(row['nan_observation']['native'],'disabled')
                self.assertEqual(row['nan_observation']['decision'],'verified')
                self.assertEqual(row['counters']['decision_nans'],2)
            self.assertEqual(self.run_cli('clean effect.nan')['phase'],'clean')

    def test_late_cleanup_and_old_generation(self):
        self.declare(effects={'effect.repeat':{'level':'medium'}})
        a=self.run_cli('inject effect.repeat')
        self.assertEqual(a['level'],'medium')
        self.run_cli('clean effect.garbled',code=4)
        self.run_cli('clean effect.repeat')
        msg=self.native.calls[-1]
        self.run_cli('inject effect.garbled')
        for w in self.native.workers:
            self.assertFalse(self.native.call(w,msg)['ok'])
        self.assertEqual(self.run_cli('query effect.garbled')['phase'],'active')
        self.run_cli('query effect.repeat',code=4)
        self.run_cli('clean effect.garbled')

    def test_local_receipt_check_requires_independent_roster(self):
        from tools.service_validation.effect_receipts import main
        self.native=Native(((3,1),(0,2)))
        self.native.visible='first'
        out=self.config.parent
        steps=[]
        with self.assertLogs('vllm.dcat.effects',level='INFO') as captured:
            for i,action in enumerate(('inject','query','clean','query')):
                result=self.run_cli(action+' effect.repeat',code=3)
                self.assertEqual(result['confirmation'],'first_group_only')
                path=out/str(i)
                path.write_text(json.dumps(result))
                steps.append(str(path))
        log=out/'worker.log'
        def check(roster,lines,code):
            log.write_text('\n'.join(lines),encoding='utf-8')
            args=['check','--model','model','--log',str(log),'--groups',json.dumps(roster),*steps]
            sink=io.StringIO()
            with patch.object(sys,'argv',args),redirect_stdout(sink):
                self.assertEqual(main(),code,sink.getvalue())
            return json.loads(sink.getvalue())['verification']
        self.assertEqual(check(self.native.groups,captured.output,0),'all_groups')
        for roster in ((),((3,1),),((3,1),(2,0)),((3,1),()),((3,True),(0,2))):
            self.assertEqual(check(roster,captured.output,4),'unconfirmed')
        self.assertEqual(check(self.native.groups,captured.output[:-1],4),'unconfirmed')

    def test_independent_per_worker_log_cycle(self):
        from tools.service_validation.effect_receipts import cycle
        self.native=Native(((3,1),(0,2)))
        self.native.visible='first'
        def send(verb):
            return self.run_cli(verb+' effect.repeat',code=3)
        with self.assertLogs('vllm.dcat.effects',level='INFO') as captured:
            a=send('inject')
            for w in self.native.workers[2:]:
                w.model_runner._sample(scores())
            q=send('query')
            hidden=self.native.workers[-1]._dcat_effect_state.hook
            hidden.pending=1
            bad=send('clean')
            hidden.pending=0
            done=send('clean')
            last=send('query')
        self.assertEqual(bad['phase'],'clean')
        self.assertNotEqual(bad['receipt'],done['receipt'])
        lines=captured.output
        self.assertFalse(any('"model":' in line or 'logits' in line or 'req_ids' in line for line in lines))
        controls=[a,q,done,last]
        report=cycle(controls,lines,self.native.groups,'model')
        self.assertTrue(report['all_hooks_removed'])
        self.assertFalse(report['counters_per_worker'][3])
        self.assertEqual(report['counters_per_worker'][2]['changed'],2)
        for chain,log,groups in (
                ([a,q,bad,last],lines,self.native.groups),
                (controls,lines[:-1],self.native.groups),
                (controls,lines+lines[-1:],self.native.groups),
                (controls,lines,((3,0),(1,2))),
                (controls,lines[:-1]+[lines[-1].replace(self.native.workers[-1]._dcat_effect_state.boot,'f'*32)],self.native.groups)):
            with self.assertRaises(ValueError):
                cycle(chain,log,groups,'model')

    def test_hidden_dp_rejection_and_retry(self):
        self.native=Native(((3,1),(0,2)))
        self.native.visible='first'
        a=self.run_cli('inject effect.repeat',code=3)
        self.assertEqual(a['confirmation'],'first_group_only')
        self.assertTrue(all(row['phase']=='active' for row in self.native.last))
        self.native.workers[0].model_runner._sample(scores())
        self.native.failure=(2,'clean')
        q=self.run_cli('clean effect.repeat',code=3)
        self.assertEqual(q['confirmation'],'first_group_only')
        self.assertFalse(self.native.last[-1]['ok'])
        self.assertTrue(self.native.workers[-1]._dcat_effect_state.hook.bound())
        self.assertEqual(self.run_cli('query effect.repeat',code=3)['phase'],'clean')
        self.native.failure=None
        end=self.run_cli('clean effect.repeat',code=3)
        self.assertTrue(all(row['phase']=='clean' for row in self.native.last))
        self.assertEqual(a['generation'],end['generation'])
        self.assertEqual(self.native.last[-1]['counters'],{})

    def test_whole_world_and_group_rejections(self):
        self.native=Native(((3,1),(0,2)))
        q=self.run_cli('inject effect.repeat')
        self.assertEqual(q['confirmation'],'all_groups')
        bad=self.native.workers[-1]
        bad.observed[1].ranks.reverse()
        self.assertEqual(self.run_cli('query effect.repeat',code=4)['confirmation'],'failed')
        bad.observed[1].ranks.reverse()
        self.run_cli('clean effect.repeat')

    def test_partial_install_and_timeout_compensate(self):
        self.native.failure=(1,'inject')
        q=self.run_cli('inject effect.repeat',code=4)
        self.assertEqual(q['cleanup']['phase'],'clean')
        self.native.failure=None
        self.native.drop='inject'
        q=self.run_cli('inject effect.repeat',code=4)
        self.assertEqual(q['confirmation'],'unknown')
        self.assertEqual(q['cleanup']['phase'],'clean')
        self.assertEqual(q['generation'],q['cleanup']['generation'])

    def test_lost_cleanup_reply_and_replacement(self):
        self.run_cli('inject effect.repeat')
        self.native.drop='clean'
        self.run_cli('clean effect.repeat',code=4)
        self.native.drop=None
        self.run_cli('clean effect.repeat')
        self.native=Native()
        self.run_cli('clean effect.repeat',code=4)
        self.assertTrue(all(row['phase']=='idle' for row in self.native.last))

    def test_list_fault_dispatch_precedes_socket_and_registry_stays_independent(self):
        from dcatpfi_tools import service_socket
        variants=(('list',),('list fault',),('list','fault'))
        with patch.object(service_socket,'call',side_effect=OSError('precision fixture')) as transport:
            reference=self.run_cli('list','--effects')
            for argv in variants:
                self.assertEqual(self.run_cli(*argv),reference)
            self.assertEqual(self.run_cli('list',registry=True),reference)
            self.assertEqual(self.run_cli('list','--effects',registry=True),reference)
            transport.assert_not_called()
            for config in (True,False):
                if not config:
                    self.config.unlink()
                with patch.dict(os.environ,DCAT_SERVICE_ENABLED='1'):
                    for registry,argv in [(False,a) for a in variants]+[(True,('list',))]:
                        with redirect_stdout(io.StringIO()) as output,patch.object(sys,'argv',['test',*argv]):
                            self.assertEqual(service_entry.run(registry),4)
                        receipt = Path(output.getvalue().split('JSON_FILE=')[-1].strip())
                        failure = json.loads(receipt.read_bytes())
                        self.assertEqual(failure['code'],'precision fixture')
                        self.assertTrue(failure['control_transport_error'] and failure['state_unchanged'])
                        self.assertNotIn('status_unknown',failure)
                        transport.assert_called_once()
                        self.assertEqual(transport.call_args.args[0],'list')
                        transport.reset_mock()
                    for reg in (True,False):
                        self.assertEqual(self.run_cli('list','--effects',code=4,registry=reg)['reason'],
                                         'EFFECT_SEPARATE_CLIENT')
                    transport.assert_not_called()
            self.assertTrue(all(client.route(v) is None for v in variants))

    def test_guard_and_unrelated_command(self):
        self.assertIsNone(client.route(['inject quant.saturation']))
        self.assertIsNone(client.route(['show','norm.output_gain'],True))
        self.run_cli('inject effect.unknown',code=4)
        self.run_cli('inject effect.repeat --layers 1',code=4)
        with patch.dict(os.environ,{'DCAT_SERVICE_ENABLED':'1'}):
            self.assertIsNone(client.route(['list']))
            self.run_cli('inject effect.repeat',code=4)
        with patch.dict(os.environ,{'VLLM_SERVER_DEV_MODE':'0'}):
            self.run_cli('inject effect.repeat',code=4)
        self.assertFalse(any(hasattr(w,'_dcat_effect_state') for w in self.native.workers))
        self.declare(token='bad')
        self.run_cli('list',code=4)

    def test_member_loss_duplicate_and_boot(self):
        a=self.run_cli('inject effect.repeat')
        m=self.native.calls[-1]
        for rows in (a['workers'][:1],a['workers']*2):
            with self.assertRaises(ValueError):
                client.review(m,dict(results=rows))
        self.native.workers[-1]._dcat_effect_state.boot='b'*32
        self.assertEqual(self.run_cli('query effect.repeat',code=4)['reason'],'EFFECT_BOOT_DRIFT')

    def test_http_fixed_method_and_local_connection(self):
        record=[]
        class Conn:
            def __init__(self,host,port,timeout):
                assert (host,port)==('127.0.0.1',1234)
            def request(self,*args):
                record.append(args)
            def getresponse(self):
                return NS(status=200,read=lambda n:b'{"results":[]}')
            def close(self):
                pass
        with patch.object(client.http.client,'HTTPConnection',Conn):
            client._request(1234)
            client._request(1234,dict(action='query'))
        self.assertEqual(record[0],('GET','/v1/models'))
        self.assertEqual(record[1][:2],('POST','/collective_rpc'))
        self.assertEqual(json.loads(record[1][2])['method'],'dcat_effect')
        self.assertEqual(json.loads(json.loads(record[1][2])['args'][0]),{'action':'query'})
