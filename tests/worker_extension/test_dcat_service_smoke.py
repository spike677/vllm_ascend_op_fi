import json,os,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
from dcat_smoke import run,validate_audit


class DcatAudit(unittest.TestCase):
    def test_all_ranks_and_all_resources_are_required(self):
        import copy
        rows=[dict(rank=r,leases=0,owners=0,bindings=0,wrappers=0,permit_present=False) for r in (0,1)]
        validate_audit(rows);validate_audit(rows,unpermitted=True)
        for mutate in (lambda v:v.pop(),lambda v:v[1].update(rank=0),
                       lambda v:v[0].pop('bindings'),lambda v:v[0].update(wrappers=1),
                       lambda v:v[0].update(bindings=1),lambda v:v[0].update(owners=False)):
            bad=copy.deepcopy(rows);mutate(bad)
            with self.assertRaisesRegex(RuntimeError,'ALL_RANK_AUDIT'):validate_audit(bad)
        rows[0]['permit_present']=True
        with self.assertRaisesRegex(RuntimeError,'ALL_RANK_AUDIT'):validate_audit(rows,unpermitted=True)


@unittest.skipUnless(os.name=='posix','real Unix product transport')
class DcatServiceSmoke(unittest.TestCase):
    def test_read_only_real_cli_does_not_enable_or_run_inference(self):
        with tempfile.TemporaryDirectory(prefix='dcat-') as td:
            root=Path(td);name='18.api_half'
            metadata=root/'meta.json';metadata.write_text(json.dumps(dict(mechanisms=[dict(mechanism=name,
                class_id='A.perturb',coverage=[dict(row=18,type='phenomenon')],aliases=[],parameters={})])))
            def forbidden(*args,**kwargs):raise AssertionError('NO_CONTROL_ALLOWED')
            client=NS(config=NS(mechanism=name),identity=NS(owner='cpu-owner'),bound=False,
                capabilities=lambda:[dict(status='PRODUCT_CANDIDATE',mechanism=name,mode='PRODUCT_ACCEPTANCE_ONLY',
                    product_qualified=False,registration_sha256='a'*64,admission_record_sha256=None,
                    range={},named_variant=name,registration_issue=None,external_provider=None)]*2,
                enable=forbidden,status=forbidden,disable=forbidden,detach=forbidden)
            repo=Path(__file__).resolve().parents[2]
            audit=lambda:[dict(rank=r,leases=0,owners=0,bindings=0,wrappers=0,permit_present=False) for r in (0,1)]
            with patch.dict(os.environ,{'PYTHONPATH':str(repo)+os.pathsep+str(repo/'src')}):
                result=run(root/'ro',client,forbidden,audit,metadata_path=metadata,read_only=True)
            self.assertEqual(result['status'],'READ_ONLY_ENTRY_PASSED')
            self.assertEqual([c['command'] for c in result['commands']],['list fault','show '+name])
            self.assertFalse(result['qualification_granted'])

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
            import copy
            other=copy.copy(client);other.config=NS(mechanism='22.wrong_row')
            other.identity=NS(owner='other-cpu-owner')
            other.capabilities=lambda:[dict(c,mechanism='22.wrong_row',named_variant='22.wrong_row') for c in client.capabilities()]
            data=json.loads(metadata.read_text());meta=dict(data['mechanisms'][0],mechanism='22.wrong_row')
            data['mechanisms'].append(meta);metadata.write_text(json.dumps(data))
            repo=Path(__file__).resolve().parents[2]
            with patch.dict(os.environ,{'PYTHONPATH':str(repo)+os.pathsep+str(repo/'src')}):
                result=run(root/'smoke',client,control('request',dict(choices=[dict(text='cpu fixture only')])),
                    lambda:[dict(rank=r,leases=0,owners=0,bindings=0,wrappers=0) for r in (0,1)],metadata_path=metadata,other_client=other)
            self.assertEqual(calls,['enable','request','status','status','disable','detach'])
            self.assertEqual(result['status'],'PASSED')
            self.assertEqual(len(result['commands']),11)
            self.assertTrue(all(r['exit_code']==r['expected_exit'] for r in result['commands']))
            self.assertEqual([r['expected_code'] for r in result['commands'] if r['expected_exit']==4],
                ['PRODUCT_SESSION_ALREADY_ACTIVE']*4+['PRODUCT_SESSION_NOT_ACTIVE']*2)
            self.assertFalse(result['qualification_granted'])
