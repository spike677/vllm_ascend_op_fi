import copy
import hashlib
import json
from pathlib import Path
import unittest
import tempfile
from unittest.mock import patch
from dcatpfi_tools.serving import frontend_entries
from dcatpfi_tools.serving_start import HTTPExecutor


class InstalledServing(unittest.TestCase):
    def _configure_deadline_case(self, refusal=False):
        from dcatpfi_tools.serving_start import run
        calls=[]
        class Executor:
            def __init__(self,*args):pass
            def post(self,*args,**kwargs):return dict(choices=[dict(text='baseline')])
            def collective_rpc(self,method,*,args=(),kwargs=None,timeout=120):
                action=args[0];calls.append((action,timeout))
                if action=='capture_stop':return [[dict(tokens=[1,2])] for _ in range(2)]
                if action=='configure':
                    # Reproduce a successful 131s configure without sleeping.
                    if timeout<131:raise TimeoutError('RPC_CONFIGURE_DEADLINE')
                    if refusal:return [dict(status='REFUSED',rank=r,reason='IDENTITY_MISMATCH') for r in range(2)]
                    return [dict(rank=r,mechanisms=['18.api_half'],deployment=dict(tp=2,rank=r),unavailable={}) for r in range(2)]
                return [dict(rank=r) for r in range(2)]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);raw=json.dumps(dict(records=[],implementation_sha256='a'*64)).encode()
            path=root/'registry.json';path.write_bytes(raw)
            config=dict(mechanisms=['18.api_half'],profile='text_1024_tokens4',registry_path=str(path),
                registry_sha256=hashlib.sha256(raw).hexdigest(),api_base='http://127.0.0.1:18000',
                operator='trusted',persistent_operator='persistent',served_model_name='qwen')
            with patch('dcatpfi_tools.serving_start.HTTPExecutor',Executor),patch('dcatpfi_tools.serving.serve') as serve:
                if refusal:
                    with self.assertRaisesRegex(ValueError,'DEPLOYMENT_CONTROL_REFUSED:.*IDENTITY_MISMATCH'):
                        run(config,root/'service')
                    serve.assert_not_called()
                else:
                    run(config,root/'service');serve.assert_called_once()
                    self.assertEqual(serve.call_args.kwargs['names'],['18.api_half'])
        self.assertEqual([v for action,v in calls if action=='configure'],[600])
        self.assertTrue(all(v==120 for action,v in calls if action!='configure'))
        self.assertFalse(any(action in ('enable','disable','permit') for action,_ in calls))

    def test_full_profile_configure_can_finish_after_default_rpc_deadline(self):
        self._configure_deadline_case()

    def test_configure_refusal_is_preserved_without_retry(self):
        self._configure_deadline_case(refusal=True)

    def test_host_config_kinds_match_worker_catalog(self):
        from dcatpfi_tools.serving_config import persistent_names,resolve
        from demoncat.runtime.vllm_ascend.worker_extension.qwen38.catalog import persistent_factories,resolve as worker_resolve
        root=Path(__file__).resolve().parents[2]
        names=[r['mechanism'] for r in json.loads((root/'dcatpfi_tools/metadata.json').read_bytes())['mechanisms']]
        factories=persistent_factories()
        self.assertEqual(persistent_names(),set(factories))
        for name in names:
            try:expected=worker_resolve(name,factories)
            except ValueError:continue
            with self.subTest(name=name):
                actual=resolve(name,persistent_names());self.assertEqual((actual[0],actual[2]),(expected[0],expected[2]))

    def test_registered_projection_is_exact_and_unverified_is_not_persisted(self):
        doc=dict(records=[dict(l3=dict(mechanism='18.api_half',registration_sha256='a'*64),
                               environment={'range':{'max_context':1024,'max_tokens':4}})])
        caps={'18.api_half':[dict(registration_sha256='b'*64,admission_record_sha256='c'*64,
                                 environment_status='VERIFIED_ENVIRONMENT',range={'max_context':8192,'max_tokens':64})]}
        before=copy.deepcopy(doc);value=frontend_entries(doc,caps,'normal')[0]
        self.assertEqual(value['validated_range'],doc['records'][0]['environment']['range'])
        self.assertEqual(value['range'],caps['18.api_half'][0]['range'])
        self.assertEqual(doc,before)
        caps['18.api_half'][0]['environment_status']='UNVERIFIED_ENVIRONMENT'
        self.assertEqual(frontend_entries(doc,caps,'normal'),[])

    def test_worker_admin_endpoint_is_local_only(self):
        self.assertEqual(HTTPExecutor('http://127.0.0.1:18937').base,'http://127.0.0.1:18937')
        for base in ('https://example.org','http://0.0.0.0','http://192.0.2.2','file:///tmp/data'):
            with self.subTest(base=base),self.assertRaisesRegex(ValueError,'PRIVATE_LOCAL'):
                HTTPExecutor(base)

    def test_b2_host_changes_are_limited_to_lifecycle_and_query_modules(self):
        root=Path(__file__).resolve().parents[2]
        before=root/'reference_host/dcatpfi_reference_host'
        after=root/'dcatpfi_tools/reference_host'
        old={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in before.glob('*.py')}
        new={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in after.glob('*.py')}
        self.assertEqual(set(new),set(old))
        self.assertEqual({n for n in new if new[n]!=old[n]}, {'clients.py','session.py','control.py'})

    def test_typical_plan_has_explicit_product_routes_for_every_profile(self):
        from dcatpfi_tools.serving_config import descriptors_for
        root=Path(__file__).resolve().parents[2]
        # This is the shipped plan; no mechanism is invented from its row number.
        path=root/'releases/yellow-handoff/p5-b1/demo/typical-rows.json'
        if not path.exists():self.skipTest('Full repository plan checked separately from isolated CPU archive')
        rows=[r for r in json.loads(path.read_bytes())['rows'] if r.get('mechanism')]
        self.assertEqual(len(rows),31)
        for row in rows:
            with self.subTest(row=row['row']):
                self.assertIn(row['mechanism'],descriptors_for([row['mechanism']],row['profile']))
