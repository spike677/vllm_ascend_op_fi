import copy, unittest
from fault_injection.b3.composition_gate import CONDITIONS, assess
from fault_injection.b3.composition_prediction import predict

REF=dict(path='model.py',sha256='a'*64,line=9)
ADAPTERS={'x':dict(declared_patterns=['edge'])}
def facts():
    return dict(composition_patterns=[dict(adapter='x',pattern='edge')],conditions={k:dict(state='MATCHED',evidence=[REF],confidence='HIGH') for k in CONDITIONS})
class Tests(unittest.TestCase):
    def test_positive_exact_live_gate(self):
        f=facts();p=predict(f,ADAPTERS,fidelity='proxy')
        self.assertEqual(p['state'],'EXPECTED_OPEN');self.assertEqual(p['static_gate'],assess(f,ADAPTERS));self.assertFalse(p['open'])
    def test_negative_needs_source_and_reason(self):
        for state in ('ABSENT','INCOMPATIBLE','ADAPTER_MISSING'):
            f=facts();f['conditions']['component_protocol']=dict(state=state,reason='boundary absent',evidence=[REF])
            self.assertEqual(predict(f,ADAPTERS,fidelity='exact')['state'],'EXPECTED_CLOSED')
            f['conditions']['component_protocol']['evidence']=[]
            with self.assertRaisesRegex(ValueError,'NEGATIVE_WITHOUT_EVIDENCE'):predict(f,ADAPTERS,fidelity='exact')
    def test_missing_analysis_never_relabelled_closed(self):
        for c in CONDITIONS:
            f=facts();f['conditions'][c]['state']='UNKNOWN'
            with self.assertRaisesRegex(ValueError,'ANALYSIS_INCOMPLETE'):predict(f,ADAPTERS,fidelity='exact')
    def test_only_concrete_dynamic_branches(self):
        f=facts();f['conditions']['sharing']['state']='UNKNOWN'
        f['unresolved_dynamic_branches']=[dict(selector='config.fuse_indexer_projection',source=REF,conditions=['sharing'],alternatives=[dict(value=False,result='EXPECTED_OPEN',reason='separate packet'),dict(value=True,result='EXPECTED_CLOSED',reason='fused reader not implemented')])]
        p=predict(f,ADAPTERS,fidelity='exact');self.assertEqual(p['state'],'DYNAMIC_BRANCH');self.assertEqual(p['confidence'],'LOW')
        f['unresolved_dynamic_branches']=['dynamic path unknown']
        with self.assertRaisesRegex(ValueError,'BRANCH_INCOMPLETE'):predict(f,ADAPTERS,fidelity='exact')
    def test_branch_cannot_cover_other_missing_condition(self):
        f=facts();f['conditions']['sharing']['state']='UNKNOWN'
        f['unresolved_dynamic_branches']=[dict(selector='config.mode',source=REF,conditions=['unique_boundary'],alternatives=[dict(value=0,result='EXPECTED_OPEN',reason='x'),dict(value=1,result='EXPECTED_CLOSED',reason='y')])]
        with self.assertRaisesRegex(ValueError,'ANALYSIS_INCOMPLETE'):predict(f,ADAPTERS,fidelity='exact')
    def test_name_or_component_presence_is_not_proof(self):
        f=facts();f['conditions']['producer_consumer']['evidence']=[]
        with self.assertRaisesRegex(ValueError,'POSITIVE_WITHOUT_EVIDENCE'):predict(f,ADAPTERS,fidelity='exact')
    def test_unimplemented_pattern_must_be_explained(self):
        with self.assertRaisesRegex(ValueError,'ADAPTER_ANALYSIS'):predict(facts(),{},fidelity='exact')
    def test_unconfirmed_model_mapping_blocks_freeze(self):
        f=facts();f['unconfirmed_correspondence']=['GLM name mapping unknown']
        with self.assertRaisesRegex(ValueError,'CORRESPONDENCE'):predict(f,ADAPTERS,fidelity='exact')
if __name__=='__main__':unittest.main()
