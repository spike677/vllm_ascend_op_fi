"""Confirm only an exact independently evidenced stop, inside a temporary HOME."""
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import test_effect_client as rpc
from test_effect_channels import Tokens
from test_effect_sampling import V2
from dcatpfi_tools import effect_client as client
from tools.service_validation import effect_receipts


class StopConfirmation(unittest.TestCase):
    def setUp(self):
        self.c = rpc.Control()
        self.addCleanup(self.c.doCleanups)
        self.c.setUp()
        self.groups = ((0,1),(2,3))
        self.native = self.c.native = rpc.Native(self.groups)
        self.native.visible = 'first'
        t = Tokens()
        for w in self.native.workers:
            w.model_runner = V2()
            w.model_runner.tokenizer = t
            w.vllm_config.model_config.get_vocab_size = lambda: len(t.parts)
        self.c.declare(effects={'effect.repeat':dict(scope='body')})
        self.log = self.c.config.parent/'worker.log'
        self.steps = [self.log.with_name(str(i)+'.json') for i in range(4)]

    def capture(self, verbs=('inject','query','clean','query')):
        code = 3 if self.native.visible=='first' else 0
        with self.assertLogs('vllm.dcat.effects',level='INFO') as logged:
            for path,verb in zip(self.steps[4-len(verbs):],verbs,strict=True):
                report = self.c.run_cli(verb+' effect.repeat',code=code)
                path.write_text(json.dumps(report),encoding='utf8')
        with client._receipt(dict(model='model',port=1234)) as path:
            self.record = path
        return logged.output

    def verify(self, lines, port=None, code=0, groups=None):
        self.log.write_text('\n'.join(lines),encoding='utf8')
        argv = ['effect_receipts','--model','model','--groups',json.dumps(groups or self.groups),
                '--log',str(self.log)]
        if port is not None:
            argv += ['--confirm-port',str(port)]
        argv += list(map(str,self.steps))
        sink = io.StringIO()
        with patch.object(sys,'argv',argv),redirect_stdout(sink),patch.object(
                client,'_request',side_effect=AssertionError('offline verification issued an RPC')):
            self.assertEqual(effect_receipts.main(),code,sink.getvalue())
        return json.loads(sink.getvalue())

    def test_default_read_only_exact_confirmation_and_reinject(self):
        lines = self.capture()
        initial = self.record.read_bytes()
        clean = self.steps[2].read_bytes()
        self.assertFalse(json.loads(clean)['all_stopped'])
        with patch.object(client,'acknowledge_stop',side_effect=AssertionError('read-only')):
            report = self.verify(lines)
        self.assertEqual(report['verification'],'all_groups')
        self.assertNotIn('stop_acknowledged',report)
        self.assertEqual(self.record.read_bytes(),initial)
        self.assertEqual(self.c.run_cli('inject effect.repeat',code=4)['reason'],'EFFECT_CLEAN_REQUIRED')
        for _ in range(2):
            verified = self.verify(lines,1234)
            self.assertEqual(verified['clean_confirmation'],'first_group_only')
            self.assertTrue(verified['stop_acknowledged'])
            self.assertFalse(verified['qualification_granted'] or verified['text_verified'])
            state = json.loads(self.record.read_bytes())
            self.assertTrue(state['closed'])
            self.assertEqual(state['closed_by'],'worker_receipts')
            self.assertEqual(state['stop_receipt'],json.loads(clean)['receipt'])
            self.assertEqual(state['key']['scope'],'body')
            self.assertEqual(self.steps[2].read_bytes(),clean)
        self.native.visible = 'all'
        fresh = self.c.run_cli('inject effect.repeat')
        self.assertNotEqual(fresh['generation'],verified['generation'])
        before = self.record.read_bytes()
        self.assertEqual(self.verify(lines,1234,4)['reason'],'EFFECT_STOP_EVIDENCE')
        self.assertEqual(self.record.read_bytes(),before)
        self.c.run_cli('clean effect.repeat')

    def test_missing_dp_group_cannot_be_replaced_by_a_smaller_roster(self):
        lines = self.capture()
        dp0 = [line for line in lines if '"engine":0' in line]
        self.assertTrue(0<len(dp0)<len(lines))
        before = self.record.read_bytes()
        for groups in (self.groups,self.groups[:1]):
            self.assertEqual(self.verify(dp0,1234,4,groups)['verification'],'unconfirmed')
            self.assertEqual(self.record.read_bytes(),before)
        self.assertEqual(self.c.run_cli('inject effect.repeat',code=4)['reason'],'EFFECT_CLEAN_REQUIRED')

    def test_bad_or_wrong_port_and_stale_receipt_do_not_modify_retry(self):
        lines = self.capture()
        initial = self.record.read_bytes()
        for port,reason in ((0,'EFFECT_CHECK_PORT'),(65536,'EFFECT_CHECK_PORT'),
                            (1235,'EFFECT_NO_OWNED_OPERATION')):
            self.assertEqual(self.verify(lines,port,4)['reason'],reason)
            self.assertEqual(self.record.read_bytes(),initial)
        controls = [p.read_bytes() for p in self.steps]
        self.capture(('clean','query'))
        latest = self.record.read_bytes()
        self.assertNotEqual(initial,latest)
        for path,data in zip(self.steps,controls,strict=True):
            path.write_bytes(data)
        self.assertEqual(self.verify(lines,1234,4)['reason'],'EFFECT_STOP_EVIDENCE')
        self.assertEqual(self.record.read_bytes(),latest)

    def test_mismatched_or_incomplete_log_and_pending_native_stop_fail_closed(self):
        lines = self.capture()
        before = self.record.read_bytes()
        prefix,raw = lines[-1].split('DCAT_EFFECT_RECEIPT ',1)
        item = json.loads(raw)
        self.assertEqual((item['rank'],item['phase']),(3,'clean'))
        self.assertTrue(item['stopped'])
        for changes in (dict(boot='f'*32),dict(generation='e'*32),dict(scope='generation'),
                        dict(pending=1),dict(stopped=False),dict(transfer={'pending':True}),
                        dict(transfer={'pending':False,'guard_error':'EFFECT_TRANSFER_ERROR'}),
                        dict(transfer={'pending':False,'deferred':True}),
                        dict(model_sha256='a'*64),dict(attached=True)):
            bad = prefix+'DCAT_EFFECT_RECEIPT '+json.dumps(dict(item,**changes))
            self.assertEqual(self.verify(lines[:-1]+[bad],1234,4)['verification'],'unconfirmed')
            self.assertEqual(self.record.read_bytes(),before)
        for bad in (lines[:-1],lines+lines[-1:],
                    lines[:-1]+[prefix+'DCAT_EFFECT_RECEIPT {"rank":3,'+raw[1:]]):
            self.assertEqual(self.verify(bad,1234,4)['verification'],'unconfirmed')
            self.assertEqual(self.record.read_bytes(),before)

        # Dropping target details on one hidden rank must not bypass the fence.
        partial = []
        for line in lines:
            head,raw = line.split('DCAT_EFFECT_RECEIPT ',1)
            row = json.loads(raw)
            if row['rank']==3:
                row.get('sampling',{}).pop('target',None)
                if row['phase']=='clean':
                    row['stopped'] = False
            partial.append(head+'DCAT_EFFECT_RECEIPT '+json.dumps(row))
        self.assertEqual(self.verify(partial,1234,4)['reason'],'EFFECT_CHECK_CLEAN')
        self.assertEqual(self.record.read_bytes(),before)
        # Optional telemetry can remain unverified without blocking a safe stop.
        soft = dict(pending=False,audit='unverified',warnings=['loaded'],remote_read_verified=False)
        good = prefix+'DCAT_EFFECT_RECEIPT '+json.dumps(dict(item,transfer=soft))
        self.assertTrue(self.verify(lines[:-1]+[good],1234)['stop_acknowledged'])

    def test_all_groups_needs_no_local_confirmation(self):
        self.native.visible = 'all'
        lines = self.capture()
        before = self.record.read_bytes()
        with patch.object(client,'acknowledge_stop',side_effect=AssertionError('already complete')):
            report = self.verify(lines,1234)
        self.assertEqual(report['clean_confirmation'],'all_groups')
        self.assertFalse(report['stop_acknowledged'])
        self.assertEqual(before,self.record.read_bytes())
