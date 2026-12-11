import copy
import unittest
from framework_analysis.composition_v3 import compile_facts, digest


def inputs():
    ref=dict(path='model.py',sha256='a'*64,line=10)
    graph=dict(root='model:LM',image_digest='image',source_files={'model.py':'a'*64},
        calls=[dict(id='p',source=ref),dict(id='c',source=ref)],
        data_flow=[dict(producer='p',consumer='c',variable='x')])
    specs=[dict(component='Norm',image_digest='image',source_evidence=[ref],boundary='Norm.forward',
        producer='norm result',consumers=['attention'],binding='after load',recovery='discard result')]
    contract=dict(id='norm',public_name='norm.gain',internal_name='gain',
        boundary_types=['module_output'],composition_patterns=[dict(adapter='norm',pattern='plain_norm')])
    checks={k:dict(state='MATCHED',reason='reviewed semantic join',evidence=[ref]) for k in
        ('component_protocol','producer_consumer','sharing','unique_boundary','lifecycle_recovery')}
    checks['sharing'].update(storage_owners=['request'],alias_policy='private output')
    checks['unique_boundary'].update(binding_phase='after load',target_identity_rule='actual callable and path')
    checks['lifecycle_recovery'].update(lifetime='one forward',recovery_action='discard',recovery_owner='request')
    review=dict(contract='norm',graph_sha256=digest(graph),specifications_sha256=digest(specs),
        implementation='model:LM',image_digest='image',condition_reviews=checks,
        boundaries=dict(module_output=dict(component='Norm',component_entry='Norm.forward',evidence=[ref],
            producer_call='p',consumer_calls=['c'],consumer_mapping=[dict(spec_consumer='attention',calls=['c'])],
            edges=[dict(producer='p',consumer='c',variable='x',kind='LEXICAL_VALUE_FLOW')])))
    return contract,graph,specs,review


class Tests(unittest.TestCase):
    def test_prediction_keeps_reviewed_subset_and_live_requirement(self):
        from framework_analysis.composition_v3 import compile_prediction
        args=inputs();args[0]['fidelity']='MECHANISM_PROXY'
        args[3].update(coverage='DENSE_ONLY_SHARED_EXCLUDED',runtime_requirement='live_subset_check')
        result=compile_prediction(*args,{},lambda facts,adapters,**kw:dict(state='EXPECTED_OPEN'))
        self.assertEqual(result['coverage'],'DENSE_ONLY_SHARED_EXCLUDED')
        self.assertEqual(result['runtime_requirement'],'live_subset_check')

    def test_complete_join_has_five_independent_proofs(self):
        facts=compile_facts(*inputs())
        self.assertEqual(len(facts['conditions']),5)
        self.assertTrue(all(p['state']=='MATCHED' for p in facts['conditions'].values()))

    def test_changed_graph_and_s2_do_not_reuse_review(self):
        for which in (1,2):
            args=list(inputs());args[which]=copy.deepcopy(args[which])
            if which==1:args[which]['calls'].pop()
            else:args[which][0]['recovery']='changed'
            with self.assertRaisesRegex(ValueError,'CHANGED'):compile_facts(*args)

    def test_class_presence_does_not_prove_edge(self):
        args=inputs();args[1]['data_flow']=[];args[3]['graph_sha256']=digest(args[1])
        with self.assertRaisesRegex(ValueError,'EDGE_NOT_IN_GRAPH'):compile_facts(*args)

    def test_all_s2_consumers_must_be_joined_or_excluded(self):
        args=inputs();args[2][0]['consumers'].append('second QMM');args[3]['specifications_sha256']=digest(args[2])
        with self.assertRaisesRegex(ValueError,'CONSUMER_COVERAGE'):compile_facts(*args)

    def test_missing_recovery_owner_cannot_be_positive(self):
        args=inputs();del args[3]['condition_reviews']['lifecycle_recovery']['recovery_owner']
        with self.assertRaisesRegex(ValueError,'RECOVERY_MAPPING'):compile_facts(*args)

    def test_invalid_source_and_incomplete_analysis_are_errors(self):
        args=inputs();args[3]['condition_reviews']['sharing']['evidence']=[dict(path='other',sha256='a'*64)]
        with self.assertRaisesRegex(ValueError,'ANALYSIS_MISSING'):compile_facts(*args)
        args=inputs();del args[3]['condition_reviews']['unique_boundary']
        with self.assertRaisesRegex(ValueError,'ANALYSIS_MISSING'):compile_facts(*args)

    def test_absent_component_requires_decisive_cited_fact(self):
        args=inputs();args[3]['exclusion']=dict(state='ABSENT',reason='No visual subtree in configured text model',
            decisive_fact='constructor only creates language model',evidence=[dict(path='model.py',sha256='a'*64)])
        self.assertTrue(all(p['state']=='ABSENT' for p in compile_facts(*args)['conditions'].values()))
        del args[3]['exclusion']['decisive_fact']
        with self.assertRaisesRegex(ValueError,'EXCLUSION_REASON'):compile_facts(*args)

    def test_missing_producer_alternative_and_mutually_exclusive_edge_refused(self):
        args=inputs();args[1]['calls'].append(dict(id='p2',source=args[1]['calls'][0]['source']))
        args[3]['graph_sha256']=digest(args[1]);args[3]['boundaries']['module_output']['producer_calls']=['p','p2']
        with self.assertRaisesRegex(ValueError,'UNCONSUMED_PRODUCER'):compile_facts(*args)
        args=inputs();args[1]['calls'][0]['conditions']=['flag'];args[1]['calls'][1]['conditions']=['not (flag)']
        args[3]['graph_sha256']=digest(args[1])
        with self.assertRaisesRegex(ValueError,'MUTUALLY_EXCLUSIVE'):compile_facts(*args)

    def test_selected_scope_cannot_be_silently_reduced(self):
        args=inputs();args[0]['selection']=['layers',['input_norm','post_norm']]
        args[3]['selection']=['layers',['input_norm']]
        with self.assertRaisesRegex(ValueError,'SELECTION_COVERAGE'):compile_facts(*args)

    def test_cross_model_image_and_boundary_rejected(self):
        for field,value in [('implementation','different:LM'),('image_digest','other')]:
            args=inputs();args[3][field]=value
            with self.assertRaisesRegex(ValueError,'CORRESPONDENCE'):compile_facts(*args)
        args=inputs();args[0]['boundary_types'].append('kv_write')
        with self.assertRaisesRegex(ValueError,'BOUNDARY_MISSING'):compile_facts(*args)

    def test_artifact_exclusion_bound_to_exact_context(self):
        args=inputs();ref=dict(path='config.json',sha256='b'*64,kind='model_configuration')
        context=dict(implementation='model:LM',image_digest='image',evidence=[ref],quantization=None)
        args[3]['context_sha256']=digest(context)
        args[3]['exclusion']=dict(state='INCOMPATIBLE',reason='BF16 artifact, INT8-only implementation',
            decisive_fact='quantization=None; stored projection dtype=BF16',evidence=[ref])
        self.assertEqual(compile_facts(*args,context)['conditions']['component_protocol']['state'],'INCOMPATIBLE')
        with self.assertRaisesRegex(ValueError,'CONTEXT_REQUIRED'):compile_facts(*args)
        context['quantization']='W8A8'
        with self.assertRaisesRegex(ValueError,'CONTEXT_CHANGED'):compile_facts(*args,context)

    def test_context_cannot_override_graph_or_cross_model(self):
        for context,error in [
            (dict(implementation='other',image_digest='image',evidence=[]),'CORRESPONDENCE'),
            (dict(implementation='model:LM',image_digest='image',evidence=[dict(path='model.py',sha256='b'*64,kind='product_implementation')]),'IDENTITY_CONFLICT')]:
            args=inputs();args[3]['context_sha256']=digest(context)
            with self.assertRaisesRegex(ValueError,error):compile_facts(*args,context)


if __name__=='__main__':unittest.main()
