import json
from pathlib import Path
import tempfile
import unittest
from p3_role_profiles import verify_long_prompt,merge_provenance,configure_kv_window


class LongPromptTests(unittest.TestCase):
    def test_native_preload_is_dedicated_sha_checked_and_after_install(self):
        from p3_role_profiles import configure_native_collective,HCCL_SHA
        shell='unset LD_PRELOAD\npip install wheel\nexec python -P -m dcatpfi_tools.b3_serve "$@"\n'
        library=Path.cwd()/'native/libb3_hccl_quant.so'
        name='comm.allreduce_quant.native'
        out,mounts=configure_native_collective(shell,[name],library,HCCL_SHA)
        self.assertLess(out.index('pip install'),out.index('export LD_PRELOAD'))
        self.assertIn(':ro',mounts[0]);self.assertIn(HCCL_SHA,out)
        for names in (None,[],['norm.output_gain'],[name,'norm.output_gain']):
            self.assertEqual(configure_native_collective(shell,names,library,None),(shell,[]))
        with self.assertRaisesRegex(AssertionError,'HCCL_ARTIFACT_CHANGED'):
            configure_native_collective(shell,[name],library,'0'*64)
        with self.assertRaisesRegex(AssertionError,'HCCL_SERVICE_ENTRY_REQUIRED'):
            configure_native_collective('wrong entry',[name],library,HCCL_SHA)

    def test_mla_negative_kv_names_do_not_install_full_attention_barrier(self):
        args=['--enforce-eager'];shell='export DCAT_B3_AUTHORITY=dedicated-candidate\n'
        names=['kv.key_quant.int4.token_post','mlp.contribution_loss']
        self.assertEqual(configure_kv_window(args,shell,names,model='v2lite'),(args,shell))
        actual,script=configure_kv_window(args,shell,names,model='glm')
        self.assertIn('--no-async-scheduling',actual)
        self.assertIn('DCAT_B3_KV_ENGINE=1',script)
        self.assertEqual(names,['kv.key_quant.int4.token_post','mlp.contribution_loss'])

    def test_kv_uses_reviewed_synchronous_step_and_other_windows_unchanged(self):
        args=['--enforce-eager'];shell='export DCAT_B3_AUTHORITY=dedicated-candidate\n'
        for names in (None,['kv.key_quant.int4.token_post']):
            actual,script=configure_kv_window(args,shell,names)
            self.assertIn('--no-async-scheduling',actual)
            self.assertIn('DCAT_B3_KV_ENGINE=1',script)
        self.assertEqual(configure_kv_window(args,shell,['norm.output_gain']),(args,shell))
        self.assertEqual(args,['--enforce-eager'])

    def test_same_manifest_hash_enriches_metadata_without_losing_other_sources(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'manifest.json'
            path.write_text(json.dumps({'a19':{'sha256':'same','path':'/sealed/manifest'}}))
            merged=merge_provenance(path,{'a19':{'sha256':'same'},'a06':{'sha256':'other'}})
            self.assertEqual(merged['a19']['path'],'/sealed/manifest')
            self.assertEqual(merged['a06']['sha256'],'other')
            with self.assertRaisesRegex(AssertionError,'IDENTITY_DRIFT'):
                merge_provenance(path,{'a19':{'sha256':'changed'}})
            with self.assertRaisesRegex(AssertionError,'METADATA_DRIFT'):
                merge_provenance(path,{'a19':{'sha256':'same','path':'/wrong/manifest'}})

    def test_measured_threshold_and_count_required_before_inject(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            body=dict(model='acceptance',prompt=[1]*4100,max_tokens=4)
            (root/'validation.json').write_text(json.dumps({'profiles':{'8k':{'request':body}}}))
            (root/'rope8k-tokenize-request.json').write_text(json.dumps(dict(model='acceptance',prompt='sealed long prompt',add_special_tokens=True)))
            calls=[]
            def request(path,body,timeout):
                calls.append((path,body,timeout));return dict(count=4100,tokens=[1]*4100)
            verify_long_prompt(root,request)
            self.assertEqual(calls[0][0],'/tokenize')
            self.assertTrue(calls[0][1]['add_special_tokens'])
            self.assertTrue((root/'rope8k-tokenize.json').exists())
            for count in (32,4096,8190):
                with self.assertRaisesRegex(AssertionError,'THRESHOLD_OR_CONTEXT'):
                    verify_long_prompt(root,lambda *a,**k:dict(count=count,tokens=[1]*count))
            with self.assertRaisesRegex(AssertionError,'COUNT_MISMATCH'):
                verify_long_prompt(root,lambda *a,**k:dict(count=4100,tokens=[1]))
            with self.assertRaisesRegex(AssertionError,'TOKENIZER_IDENTITY_DRIFT'):
                verify_long_prompt(root,lambda *a,**k:dict(count=4100,tokens=[2]*4100))

    def test_other_profiles_do_not_generate_extra_request(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder)/'validation.json').write_text(json.dumps(dict(profiles={'text':{}})))
            verify_long_prompt(folder,lambda *a,**k:self.fail('unexpected request'))


if __name__=='__main__':unittest.main()
