import json,pathlib,tempfile,unittest,hashlib
from unittest.mock import patch
import contract_sampling_readonly as c
from contract_b_module_window import normalized

class SamplingReadonlyPreparationTests(unittest.TestCase):
    def test_readonly_success_and_failure_always_stop_observer(self):
        for fail in (False,True):
            with tempfile.TemporaryDirectory() as tmp:
                base=pathlib.Path(tmp);source=base/'rc1-acceptance-20261206/a19';root=source/'daily-comparison/sampling_noise_bias';(root/'baseline').mkdir(parents=True)
                summary=dict(choices=[dict(index=0,text='x',finish_reason='length')],nonfinite=False,hashes=[dict(rank=0,steps=['a']),dict(rank=1,steps=['a'])])
                files={'review.json':dict(status='PASSED',source_manifest_sha256=c.C22_SHA),'baseline/summary.json':[summary], 'baseline/0-4.request.json':dict(temperature=1,seed=42,max_tokens=4,prompt='p')}
                for n,v in files.items():(root/n).write_text(json.dumps(v))
                manifest={str((root/n).relative_to(source)):c.sha(root/n) for n in files};(source/'SHA256SUMS.json').write_text(json.dumps(manifest))
                output=base/'out';output.mkdir();calls=[]
                def rpc(action,payload=None):
                    calls.append(action)
                    if action=='logits_contract_stop':return [dict(ok=True,rank=r,value=dict(page_count=1,review=dict(status='UNKNOWN'))) for r in (0,1)]
                    return []
                with patch.object(c.w,'BASE',base),patch.object(c.w,'ROOT',output),patch.object(c,'MANIFEST_SHA',c.sha(source/'SHA256SUMS.json')),patch.object(c,'rpc',rpc),patch.object(c,'zero') as zero,patch.object(c,'generate',side_effect=RuntimeError('REQUEST_FAILED') if fail else None,return_value=[normalized(summary)]):
                    result=c.capture()
                self.assertEqual(result['status'],'READONLY_PREPARATION_FAILED' if fail else 'OUTPUT_EQUAL_TO_C22')
                self.assertFalse(result['fault_installed'])
                self.assertEqual(calls,['logits_contract_start','logits_contract_stop','logits_contract_page','audit'])
                zero.assert_called_once()
if __name__=='__main__':unittest.main()
