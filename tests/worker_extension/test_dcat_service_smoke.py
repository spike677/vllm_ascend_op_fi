import json,os,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
from dcat_smoke import run


@unittest.skipUnless(os.name=='posix','real Unix product transport')
class DcatServiceSmoke(unittest.TestCase):
    def test_six_commands_transport_and_inference_order_cpu_fixture(self):
        with tempfile.TemporaryDirectory(prefix='dcat-') as td:
            root=Path(td);calls=[];name='18.api_half'
            metadata=root/'meta.json';metadata.write_text(json.dumps(dict(mechanisms=[dict(mechanism=name,
                class_id='A.perturb',coverage=[dict(row=18,type='phenomenon')],aliases=[],parameters={})])))
            def control(action,result):
                def call():calls.append(action);return result
                return call
            client=NS(config=NS(mechanism=name),identity=NS(owner='cpu-owner'),bound=False,
                capabilities=lambda:[dict(status='PRODUCT_CANDIDATE',mechanism=name,mode='PRODUCT_ACCEPTANCE_ONLY',
                    product_qualified=False,registration_sha256='a'*64,admission_record_sha256=None,
                    range={},named_variant=name,registration_issue=None,external_provider=None)]*2,
                enable=control('enable',dict(enabled=True)),status=control('status',dict(enabled=True)),
                disable=control('disable',dict(resources_zero=True)),detach=control('detach',dict(detached=True)))
            repo=Path(__file__).resolve().parents[2]
            with patch.dict(os.environ,{'PYTHONPATH':str(repo)+os.pathsep+str(repo/'src')}):
                result=run(root/'smoke',client,control('request',dict(choices=[dict(text='cpu fixture only')])),
                    lambda:[dict(rank=r,leases=0,owners=0) for r in (0,1)],metadata_path=metadata)
            self.assertEqual(calls,['enable','request','status','status','disable','detach'])
            self.assertEqual(result['status'],'PASSED')
            self.assertEqual(len(result['commands']),5)
            self.assertTrue(all(r['exit_code']==0 for r in result['commands']))
            self.assertFalse(result['qualification_granted'])
