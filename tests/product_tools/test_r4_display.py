import copy,contextlib,io,json,os,socket,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
from dcatpfi_tools.presentation import Presentation,summary
from dcatpfi_tools.observations import Observations
from dcatpfi_tools.serving_start import sampling_settings

class TTY(io.StringIO):
    def isatty(self):return True

class R4Display(unittest.TestCase):
    def test_terminal_and_script_reserve_identical_raw(self):
        value=dict(exit_code=4,error='OWNER_MISMATCH')
        for stream,prefix in ((TTY(),'详情：'),(io.StringIO(),'JSON_FILE=')):
            with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(stream):
                p=Presentation('enable',directory=d);p.emit(value)
                self.assertEqual(json.loads(p.path.read_bytes()),value)
                self.assertEqual(stream.getvalue().splitlines()[-1],prefix+str(p.path))
                self.assertLessEqual(len(stream.getvalue().splitlines()),5)

    def test_min_tokens_one_to_three_and_unchanged_four_or_long(self):
        for n in (1,2,3,4):
            inp=dict(max_tokens=n);before=copy.deepcopy(inp);s=sampling_settings(inp)
            self.assertEqual(s['max_tokens'],n);self.assertEqual(s['min_tokens'],n);self.assertEqual(inp,before)
        self.assertEqual(sampling_settings(),dict(temperature=0,seed=42,max_tokens=4,min_tokens=4,ignore_eos=True))
        for n in (16,32):
            s=sampling_settings(dict(max_tokens=n));self.assertNotIn('min_tokens',s);self.assertFalse(s['ignore_eos'])

    def test_enable_clock_is_owner_and_cycle_bound(self):
        with tempfile.TemporaryDirectory() as d:
            o=Observations(d);c=NS(identity=NS(owner='a',generation=1));o.reset('m')
            self.assertNotIn('enabled_elapsed_seconds',o.view('m',c))
            with patch('dcatpfi_tools.observations.time.monotonic',side_effect=[100.,292.]):
                o.enabled('m','a');v=o.view('m',c)
            self.assertEqual(v['enabled_elapsed_seconds'],192)
            self.assertNotIn('enabled_elapsed_seconds',o.view('m',NS(identity=NS(owner='b'))))
            o.reset('m');self.assertNotIn('enabled_elapsed_seconds',o.view('m',c))

    def test_internal_log_labels_do_not_modify_counts_or_payload(self):
        with tempfile.TemporaryDirectory() as d:
            o=Observations(d);o.reset('m')
            for origin in ('business','canary','measurement'):
                with o.scope(mechanism='m',origin=origin):o.event('request');o.completed(dict(choices=[{}]))
            rows=[json.loads(s) for s in o.path.read_text().splitlines()]
            self.assertEqual([r['display_label'] for r in rows],['业务请求','内部检查','内部检查'])
            self.assertEqual(o.counts['m'],dict(business=1,canary=1,measurement=1))

    def test_query_business_only_and_elapsed(self):
        ranks=[dict(rank=i,state='KNOWN',counters=dict(applied=100,changed=100,failed=0)) for i in (0,1)]
        v=dict(result=dict(enabled=True,ranks=ranks,counts=dict(complete=True,known_rank_total=dict(applied=200,changed=200,failed=0))),
               presentation=dict(request_counts=dict(business=1,measurement=8,canary=2),enabled_elapsed_seconds=192,elapsed_basis='SAME_ENABLE_CYCLE_MONOTONIC'))
        text='\n'.join(summary('status',v));self.assertIn('已开启 3 分 12 秒',text)
        self.assertIn('已注入 1 个请求 · 失败 0',text)
        for hidden in ('200','rank','金丝雀','owner'):self.assertNotIn(hidden,text)
        v['result']['ranks'][1]['state']='UNKNOWN';text='\n'.join(summary('status',v))
        self.assertIn('rank 1',text);self.assertNotIn('失败 0',text)

    @unittest.skipUnless(hasattr(os,'geteuid') and hasattr(socket,'AF_UNIX'),'Linux socket ownership')
    def test_fixed_endpoint_preserves_existing_and_checks_owner(self):
        from dcatpfi_tools.fixed_inference import prepare,release
        from dcatpfi_tools.service_index import private_path
        with tempfile.TemporaryDirectory() as d:
            path=prepare(Path(d)/'current/inference.sock')
            with socket.socket(socket.AF_UNIX) as first,socket.socket(socket.AF_UNIX) as second:
                first.bind(str(path));os.chmod(path,0o600);ident=private_path(path,socket=True)
                with self.assertRaisesRegex(ValueError,'EXISTING_INFERENCE'):prepare(path)
                other=path.with_name('replacement.sock');second.bind(str(other));os.chmod(other,0o600)
                path.unlink();other.rename(path)
                with self.assertRaisesRegex(ValueError,'OWNER_CHANGED'):release(ident)
                release(private_path(path,socket=True));self.assertFalse(path.exists())
