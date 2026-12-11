import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from p3_prefix_probe import run

class Tests(unittest.TestCase):
    def fixture(self,root,counts):
        counts=iter(counts);members=(2,4,6,8)
        (Path(root)/'server.log').write_text('Setting attention block size to 1536 tokens')
        def rpc(action,payload):
            if action=='group':return [dict(rank=r,ok=True,value={'members':members}) for r in members]
            return [dict(rank=r,ok=True,value=dict(owner=None,recovery_required=False,**{k:0 for k in ('active_hooks','kv_leases','method_pins','snapshots','native_regions','hccl_state','hccl_buffer_bytes','pending')})) for r in members]
        def request(path,body,timeout):
            if path=='/tokenize':return dict(count=5600,tokens=[1]*5600)
            return dict(choices=[{'text':'blue'}],usage={'prompt_tokens_details':{'cached_tokens':next(counts)}})
        def save(name,value):(Path(root)/name).write_text(json.dumps(value))
        return SimpleNamespace(request=request,save=save),SimpleNamespace(rpc=rpc)
    def test_actual_cache_reuse_then_clean_invalidation(self):
        with tempfile.TemporaryDirectory() as root:
            w,m=self.fixture(root,[0,1024,0]);run(w,m,root,'before');run(w,m,root,'after')
            before=json.loads((Path(root)/'prefix-business-before.json').read_text());after=json.loads((Path(root)/'prefix-business-after.json').read_text())
            self.assertEqual(before['request'],after['request']);self.assertFalse(after['injection'])
            from review_prefix_cache import check
            self.assertEqual(check(root,(2,4,6,8))['status'],'PASSED')
            after['response']['usage']['prompt_tokens_details']['cached_tokens']=16
            (Path(root)/'prefix-business-after.json').write_text(json.dumps(after))
            with self.assertRaises(AssertionError):check(root,(2,4,6,8))
    def test_flag_only_or_retained_cache_is_not_pass(self):
        for counts in ([0,0],[0,1024,512]):
            with tempfile.TemporaryDirectory() as root:
                w,m=self.fixture(root,counts)
                with self.assertRaises(AssertionError):run(w,m,root,'before');run(w,m,root,'after')
    def test_too_short_prompt_refuses_before_business_request(self):
        with tempfile.TemporaryDirectory() as root:
            w,m=self.fixture(root,[]);calls=[]
            def request(path,body,timeout):calls.append(path);return dict(count=1421,tokens=[1]*1421)
            w.request=request
            with self.assertRaisesRegex(AssertionError,'PROMPT_BLOCK_OR_CONTEXT'):run(w,m,root,'before')
            self.assertEqual(calls,['/tokenize'])
if __name__=='__main__':unittest.main()
