import copy,json,unittest
import test_contract as fixture
from dcatpfi_tools.records import load,sha_file,verify_evidence,Refusal,generate
from dcatpfi_tools.equivalence import ENVIRONMENT_FIELDS


class ReleaseChain(unittest.TestCase):
    setUp=fixture.Registration.setUp

    def save(self,name,value):
        path=self.root/(name+'.json');path.write_text(json.dumps(value))
        return dict(path=path.name,sha256=sha_file(path))

    def prepare(self,same_release=False):
        old=copy.deepcopy(self.record)
        final=copy.deepcopy(old);final['implementation_sha256']=old['implementation_sha256'] if same_release else 'f'*64
        self.source_hashes={p.name:sha_file(p) for p in self.root.glob('*.json')}
        env={k:'present' for k in ENVIRONMENT_FIELDS}
        env.update(tp=2,eager=True,model_config_sha256='c'*64,quant_model_description_sha256='d'*64,
            safetensors_index_sha256={'model.safetensors.index.json':'e'*64},
            deployment_parameters={'max_model_len':1024},range={'max_tokens':4},
            implementation_sha256=old['implementation_sha256'],deployment_sha256=old['deployment_sha256'])
        bundle=load(self.root/old['consistency']['path']);cycle=load(self.root/bundle['cycles'][0]['path'])
        cycle['implementation_sha256']=final['implementation_sha256']
        for w in cycle['worker_identity']:
            w['pid']+=1000;w['process_start_identity']=f"proc:fixture:{w['pid']}:20";w['worker_start_identity']+='-new'
        cycle_ref=self.save('rf-cycle',cycle)
        product=load(self.root/bundle['product_effect_raw']['path'])
        scope=copy.deepcopy(product['scopes'][0]);scope.update(worker_identity=cycle['worker_identity'],effect_raw=cycle_ref)
        census=load(self.root/old['census']['path']);census['implementation_sha256']=final['implementation_sha256']
        final['census']=self.save('rf-census',census)
        chain=dict(schema='dcat.release_chain.v1',acceptance_record=self.save('old-record',old),
            acceptance_environment=self.save('old-env',env),
            final_environment=self.save('rf-env',dict(env,implementation_sha256=final['implementation_sha256'])),
            final_cycle=cycle_ref,final_product_effect_raw=self.save('rf-product',dict(scopes=[scope])),
            semantic_review=self.save('semantics',dict(status='UNCHANGED',mechanism=old['mechanism'],
                before_implementation_sha256=old['implementation_sha256'],after_implementation_sha256=final['implementation_sha256'],
                before_semantics_sha256='9'*64,after_semantics_sha256='9'*64,
                source_comparison=self.save('source-comparison',dict(test_fixture_only=True)))))
        final['release_chain']=self.save('chain',chain)
        return final,chain

    def test_prior_release_pass_uses_own_rf_run_without_rewriting_originals(self):
        final,chain=self.prepare();verify_evidence(final,self.root)
        result=generate(fixture.META,dict(implementation_sha256=final['implementation_sha256'],records=[final]),
            {final['mechanism']:final['admission']},self.root)
        self.assertEqual(result['records'][0]['implementation_sha256'],'f'*64)
        for name,sha in self.source_hashes.items():self.assertEqual(sha_file(self.root/name),sha)

    def test_rf_pass_can_use_same_class_representative(self):
        final,chain=self.prepare(same_release=True)
        chain.update(representative_acceptance_record=chain['acceptance_record'],representative_environment=chain['acceptance_environment'])
        final['release_chain']=self.save('chain',chain);verify_evidence(final,self.root)

    def test_prior_release_cannot_borrow_representative(self):
        final,chain=self.prepare();chain['representative_acceptance_record']=chain['acceptance_record']
        final['release_chain']=self.save('chain',chain)
        with self.assertRaisesRegex(Refusal,'OWN_FINAL_RUN'):verify_evidence(final,self.root)

    def test_final_missing_recovery_or_changed_fingerprint_or_environment_refuses(self):
        for kind in ('recovery','fingerprint','environment','process','sha','negative'):
            with self.subTest(kind=kind):
                # Each preparation retains existing acceptance evidence.
                final,chain=self.prepare()
                if kind=='recovery':
                    raw=load(self.root/chain['final_product_effect_raw']['path']);raw['scopes'][0]['evidence']['ranks'][1]['bytes_restored']=False
                    chain['final_product_effect_raw']=self.save('rf-product',raw)
                elif kind in ('fingerprint','process'):
                    cycle=load(self.root/chain['final_cycle']['path'])
                    if kind=='fingerprint':cycle['workers'][0]['phases'][0]['logits'][0]['statistics']['fault_sha256']='0'*64
                    else:cycle['worker_identity']=load(self.root/'consistency-cycle0.json')['worker_identity']
                    chain['final_cycle']=self.save('rf-cycle',cycle)
                    raw=load(self.root/chain['final_product_effect_raw']['path']);raw['scopes'][0].update(effect_raw=chain['final_cycle'],worker_identity=cycle['worker_identity'])
                    chain['final_product_effect_raw']=self.save('rf-product',raw)
                elif kind=='environment':
                    env=load(self.root/chain['final_environment']['path']);env['driver']='different'
                    chain['final_environment']=self.save('rf-env',env)
                elif kind=='negative':
                    old=load(self.root/chain['acceptance_record']['path']);ad=load(self.root/old['admission']['path']);ad['ranks'][0]['negative_controls']=False
                    old['admission']=self.save('bad-admission',ad);final['admission']=old['admission'];chain['acceptance_record']=self.save('old-record',old)
                else:chain['final_cycle']['sha256']='0'*64
                final['release_chain']=self.save('chain',chain)
                with self.assertRaises(Refusal):verify_evidence(final,self.root)

    def test_final_census_cannot_use_old_identity(self):
        final,chain=self.prepare();final['census']=self.record['census']
        with self.assertRaisesRegex(Refusal,'CENSUS_IDENTITY'):verify_evidence(final,self.root)
