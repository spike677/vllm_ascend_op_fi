import hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from dcatpfi_tools.unavailable_session import UnavailableSession
from dcatpfi_tools.sessions import match_records
from dcatpfi_tools.serving_start import run


class UnavailableTests(unittest.TestCase):
    def test_display_only_candidate_never_exposes_enable(self):
        item=dict(mechanism='18.api_half',status='MECHANISM_NOT_APPLICABLE',
                  reasons=['TP_NOT_VALIDATED'],message='当前环境不适用（TP 未验证）',qualification_granted=False)
        session=UnavailableSession(item,deployment_sha256='a'*64,mode='PRODUCT_REGISTERED')
        request=dict(schema='demoncat.product.cli.v1',action='list')
        reply=session.dispatch(request,principal=0)
        self.assertEqual(reply['exit_code'],0)
        record=match_records([],dict(candidates=reply['candidates'],mode='PRODUCT_REGISTERED',deployment_sha256='a'*64))[0]
        self.assertEqual(record['applicability'],'NOT_APPLICABLE')
        for action in ('enable','disable','status','anything'):
            refused=session.dispatch(dict(request,action=action),principal=0)
            self.assertEqual(refused['exit_code'],4);self.assertFalse(refused['modified'])
        self.assertEqual(session.dispatch(request,principal=1000)['exit_code'],4)

    def test_four_rank_startup_keeps_model_and_publishes_unavailable_inventory(self):
        name='18.api_half';calls=[]
        class Executor:
            def __init__(self,*args):pass
            def post(self,*args,**kwargs):return dict(choices=[dict(text='actual-model-response')])
            def collective_rpc(self,method,*,args=(),kwargs=None,timeout=120):
                calls.append((method,args))
                action=args[0]
                if action=='capture_stop':return [[dict(tokens=[1,2])] for _ in range(4)]
                if action=='configure':
                    return [dict(rank=r,mechanisms=[],deployment=dict(tp=4,rank=r),unavailable={name:dict(
                        mechanism=name,status='MECHANISM_NOT_APPLICABLE',qualification_granted=False,
                        reasons=['TP_NOT_VALIDATED'],message='当前环境不适用（TP 未验证）')}) for r in range(4)]
                return [dict(rank=r) for r in range(4)]
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);raw=json.dumps(dict(records=[],implementation_sha256='b'*64)).encode()
            path=base/'registry.json';path.write_bytes(raw)
            config=dict(mechanisms=[name],profile='text_1024_tokens4',registry_path=str(path),
                registry_sha256=hashlib.sha256(raw).hexdigest(),api_base='http://127.0.0.1:18000',
                operator='trusted',persistent_operator='persistent',served_model_name='qwen',tensor_parallel_size=4)
            with patch('dcatpfi_tools.serving_start.HTTPExecutor',Executor),patch('dcatpfi_tools.serving.serve') as serve:
                run(config,base/'host')
            args=serve.call_args.kwargs
            self.assertEqual(args['names'],[]);self.assertIn(name,args['state']['unavailable'])
            self.assertTrue(args['state']['direct_api'])
            self.assertEqual(json.loads((base/'host/availability.json').read_bytes())['unavailable_count'],1)
            self.assertFalse(any(action[0] in ('enable','install_permit','disable') for _,action in calls))
