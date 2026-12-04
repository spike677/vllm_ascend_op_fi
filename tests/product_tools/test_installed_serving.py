import copy
import hashlib
import json
from pathlib import Path
import unittest
from dcatpfi_tools.serving import frontend_entries
from dcatpfi_tools.serving_start import HTTPExecutor


class InstalledServing(unittest.TestCase):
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

    def test_measured_mixed_deployment_routes_persistent_only_through_host(self):
        from dcatpfi_tools.business_routing import routes,allow_host_request
        from dcatpfi_tools.serving_config import persistent_names
        names=list(persistent_names())+['18.api_half','quant.batch_shared_scale','26.fia_destination']
        mapping=routes(names,measured=True)
        for name in names:
            expected='HOST_UNIX_PROXY' if name in persistent_names() else 'DIRECT_VLLM_HTTP'
            self.assertEqual(mapping[name],expected)
            if expected=='HOST_UNIX_PROXY':allow_host_request(mapping,name)
            else:
                with self.assertRaisesRegex(ValueError,'USES_VLLM'):allow_host_request(mapping,name)
        allow_host_request(mapping,None)
        with self.assertRaisesRegex(ValueError,'USE_VLLM'):
            allow_host_request(routes(['18.api_half'],measured=True),None)
        self.assertEqual(set(routes(names,measured=False).values()),{'HOST_UNIX_PROXY'})
