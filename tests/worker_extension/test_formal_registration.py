import copy,hashlib,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
from demoncat.runtime.vllm_ascend.worker_extension import formal_registration as f
from dcatpfi_tools.records import digest
from fault_injection.product_contract import request_range

class FormalRegistration(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.env={k:'value' for k in f.FIELDS};self.env.update(tp=2,eager=True,model_config_sha256='a'*64,
            quant_model_description_sha256='b'*64,safetensors_index_sha256={'model.safetensors.index.json':'c'*64})
        self.authority=NS(source='BLUE_COMBINATION',authorize_operator=lambda p,a:p=='trusted')
        self.worker=NS(rank=0,model_runner=NS(model=object()))
        self.native={};ns={}
        for role in ('postwrite','hccl_quant','hccl_observe'):
            p=self.root/role;p.write_bytes(b'fixture-'+role.encode());self.native[role]=str(p);ns[role]=hashlib.sha256(p.read_bytes()).hexdigest()
        l3=dict(mechanism='18.api_half',implementation_sha256='d'*64,mode='PRODUCT_REGISTERED',implementation_status='FORMAL_PASS',
            applicability='AVAILABLE',qualification_granted=True,expected_ranks=[0,1],release_chain={'sha256':'e'*64},admission={'sha256':'f'*64})
        l3['registration_sha256']=digest(l3)
        self.doc=dict(schema='dcat.product.formal_l3.v1',source='BLUE_COMBINATION',runtime_sha256='1'*64,implementation_sha256='2'*64,
            native_sha256=ns,transition=dict(reviewed=True,target_implementation_sha256='2'*64,source_implementation_sha256='d'*64,review_sha256='3'*64),
            records=[dict(l3=l3,environment=copy.deepcopy(self.env))])
        for p in (patch.object(f,'authority_for',return_value=self.authority),patch.object(f,'implementation_identity',return_value='1'*64),
                  patch.object(f,'identity',side_effect=lambda *a:(copy.deepcopy(self.env),dict(self.env)))):
            p.start();self.addCleanup(p.stop)

    def install(self):
        p=self.root/'registry.json';raw=json.dumps(self.doc).encode();p.write_bytes(raw)
        return f.install(self.worker,authority=self.authority,operator='trusted',path=p,expected_sha256=hashlib.sha256(raw).hexdigest(),observe_host=lambda w:None,native_paths=self.native)

    def test_formal_no_permit_and_service_parameter_changes_do_not_change_registration(self):
        self.install();first=f.registered_for(self.worker,'18.api_half')
        self.env.update(max_model_len=8192,max_num_seqs=4,max_num_batched_tokens=2048)
        second=f.registered_for(self.worker,'18.api_half')
        self.assertEqual(first['record_sha256'],second['record_sha256'])
        self.assertFalse(hasattr(self.worker,f._BLUE));self.assertTrue(second['formal_l3'])
        with self.assertRaisesRegex(RuntimeError,'NOT_REGISTERED'):f.registered_for(self.worker,'15.alias_detach')

    def test_identity_drift_and_cross_tp_refused(self):
        self.install()
        for k,v in [('driver','different'),('tp',1),('quant_model_description_sha256','f'*64)]:
            old=self.env[k];self.env[k]=v
            with self.assertRaisesRegex(RuntimeError,'IDENTITY_MISMATCH'):f.registered_for(self.worker,'18.api_half')
            self.env[k]=old

    def test_persistent_admission_uses_factory_context_not_optional_provider_attribute(self):
        from demoncat.runtime.vllm_ascend.worker_extension.deployment_authorization import acceptance_use
        l3=self.doc['records'][0]['l3'];l3['mechanism']='external.row2_faulty_requant'
        l3.pop('registration_sha256');l3['registration_sha256']=digest(l3)
        self.install();registration=f.registered_for(self.worker,l3['mechanism'])
        report=dict(mode='PRODUCT_REGISTERED',mechanism=l3['mechanism'],registration_source='BLUE_COMBINATION',
            accepted=True,actual=registration['actual'],acceptance_permit=None,
            reviewed_combination=registration['record_sha256'],product_registration=registration)
        provider=NS(persistent_protocol_version=2,_deployment_admission=(self.worker,self.worker.model_runner.model,report))
        self.assertFalse(hasattr(provider,'mechanism'))
        self.assertTrue(acceptance_use(provider,'prepare',enforce=True)['scope_valid'])
        report['mechanism']='external.unknown'
        with self.assertRaisesRegex(RuntimeError,'SCOPE_CHANGED'):acceptance_use(provider,'prepare',enforce=True)
        report['mechanism']=l3['mechanism'];registration['record_sha256']='0'*64
        with self.assertRaisesRegex(RuntimeError,'SCOPE_CHANGED'):acceptance_use(provider,'prepare',enforce=True)

    def test_external_v1_report_uses_live_binding_not_builtin_catalog(self):
        from demoncat.runtime.vllm_ascend.worker_extension.deployment_acceptance import deployment_acceptance_report
        from demoncat.runtime.vllm_ascend.worker_extension.external_provider import create_external_provider
        name='external.module_input_gain';l3=self.doc['records'][0]['l3'];l3['mechanism']=name
        l3.pop('registration_sha256');l3['registration_sha256']=digest(l3)
        self.env['model_class']='fixture.Model';self.install()
        registered=f.registered_for(self.worker,name)
        binding=NS(product=dict(mode='PRODUCT_REGISTERED',profile=name,registration_sha256=registered['record_sha256']),native_library=None)
        self.worker._demoncat_product_profiles={name:dict(mode='PRODUCT_REGISTERED')}
        with patch('demoncat.runtime.vllm_ascend.worker_extension.continuous_binding.current_binding',return_value=binding), \
             patch('demoncat.runtime.vllm_ascend.worker_extension.product_registration.authority_for',return_value=self.authority), \
             patch('demoncat.runtime.vllm_ascend.worker_extension.deployment_acceptance.observe_deployment',return_value=dict(self.env)), \
             patch('demoncat.runtime.vllm_ascend.worker_extension.deployment_acceptance._cpu_fixture',return_value=False), \
             patch('demoncat.runtime.vllm_ascend.worker_extension.external_provider.external_site',return_value=object()), \
             patch('demoncat.runtime.vllm_ascend.worker_extension.providers.product.ProductProvider',return_value=NS(mechanism=name)):
            report=deployment_acceptance_report(name,self.worker,self.worker.model_runner.model)
            self.assertTrue(report['can_prepare']);self.assertEqual(report['mode'],'PRODUCT_REGISTERED')
            self.assertIsNone(report['acceptance_permit'])
            provider=create_external_provider(self.worker,self.worker.model_runner.model,{},name,'1')
            self.assertTrue(provider._deployment_admission[2]['product_registration']['formal_l3'])
            with self.assertRaisesRegex(RuntimeError,'NOT_REGISTERED'):
                deployment_acceptance_report('external.unknown',self.worker,self.worker.model_runner.model)

    def test_native_changed_mixed_permit_and_runtime_drift_refused(self):
        self.install();Path(self.native['postwrite']).write_bytes(b'changed')
        with self.assertRaisesRegex(RuntimeError,'NATIVE_IDENTITY'):f.registered_for(self.worker,'18.api_half')
        with patch.object(f,'implementation_identity',return_value='0'*64):
            with self.assertRaisesRegex(RuntimeError,'IMPLEMENTATION'):f.registered_for(self.worker,'18.api_half')
        setattr(self.worker,f._BLUE,object())
        with self.assertRaisesRegex(RuntimeError,'MIXED_WITH_PERMIT'):f.registered_for(self.worker,'18.api_half')

    def test_missing_identity_closed_record_and_unreviewed_transition_refused(self):
        for which in ('missing','closed','transition','sha','tp'):
            doc=copy.deepcopy(self.doc)
            if which=='missing':doc['records'][0]['environment']['firmware']=None
            elif which=='closed':
                l3=doc['records'][0]['l3'];l3['implementation_status']='V1_CLOSED';l3.pop('registration_sha256');l3['registration_sha256']=digest(l3)
            elif which=='transition':doc['transition']['reviewed']=False
            elif which=='sha':doc['records'][0]['environment']['model_config_sha256']='short'
            else:doc['records'][0]['environment']['tp']=True
            with self.subTest(which=which),self.assertRaises((RuntimeError,ValueError)):f.validate(doc)

    def test_installer_requires_trusted_operator_and_pinned_bytes(self):
        p=self.root/'bad.json';p.write_text('{}')
        for operator,sha in [('untrusted','0'*64),('trusted','0'*64)]:
            with self.assertRaises(RuntimeError):f.install(self.worker,authority=self.authority,operator=operator,path=p,expected_sha256=sha,observe_host=lambda w:None,native_paths=self.native)

    def test_service_bounds_and_warnings_keep_acceptance_contract(self):
        facts=dict(request_count=2,prompt_length=2500,max_tokens=256,single_chunk=False,fresh_cache=False,
            speculative=False,lora=False,prompt_embeds=False,image_count=0,video_count=0)
        self.assertFalse(request_range(facts)['eligible'])
        result=request_range(facts,formal=True,max_context=8192)
        self.assertTrue(result['eligible']);self.assertIn('OUTSIDE_VALIDATED_RANGE',result['warnings'])
        facts['prompt_length']=8190
        self.assertFalse(request_range(facts,formal=True,max_context=8192)['eligible'])
        facts['prompt_length']=20
        self.assertFalse(request_range(facts,formal=True,max_context=8192,visual=True)['eligible'])
