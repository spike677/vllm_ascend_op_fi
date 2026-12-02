import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import Mock,patch
import batch_no_injection as contrast
from test_recovery_request_rows import fixture,NORMAL,STAGGERED


class Contrast(unittest.TestCase):
    def run_case(self,changed=False,same_partition=False):
        a=fixture(NORMAL,'a');b=fixture(NORMAL if same_partition else STAGGERED,'b')
        if changed:b[1]['request_rows'][13]['hidden'][0]['sha256']='f'*64
        ex=Mock();ex.collective_rpc.return_value=[dict(rank=r,runtime_exists=False,bindings=0,observer_active=False) for r in (0,1)]
        with tempfile.TemporaryDirectory() as root,patch.object(contrast,'capture',side_effect=[a,a,b,a,b]),patch('batch_layer_rows.first_difference',return_value={'fixture':True}):
            result=contrast.run(ex,Mock(),Path(root))
            self.assertEqual(json.loads((Path(root)/'batch-no-injection-contrast.json').read_text())['status'],result['status'])
        self.assertEqual(ex.collective_rpc.call_count,2)
        self.assertTrue(all(c.kwargs['args'][0]=='no_fault_audit' for c in ex.collective_rpc.call_args_list))
        return result

    def test_exact_rows_across_actual_partitions(self):
        self.assertEqual(self.run_case()['status'],'NO_INJECTION_EXACT_ACROSS_OBSERVED_PARTITIONS')

    def test_changed_real_row_is_not_hidden_by_packing_normalization(self):
        self.assertEqual(self.run_case(True)['status'],'NO_INJECTION_BATCH_DEPENDENCE_OBSERVED')
        self.assertEqual(self.run_case(True,True)['status'],'NO_INJECTION_DIFFERENCE_WITHOUT_CHANGED_PARTITION')

    def test_same_partition_is_not_a_successful_contrast(self):
        self.assertEqual(self.run_case(False,True)['status'],'DIFFERENT_BATCH_PARTITION_NOT_OBSERVED')

    def test_existing_runtime_refused_before_inference(self):
        ex=Mock();ex.collective_rpc.return_value=[dict(runtime_exists=True,bindings=0,observer_active=False)]
        with tempfile.TemporaryDirectory() as root,patch.object(contrast,'capture') as cap:
            with self.assertRaisesRegex(ValueError,'NEVER_ATTACHED'):contrast.run(ex,Mock(),Path(root))
            cap.assert_not_called()

    def test_decoder_boundary_join_is_request_based_and_requires_complete_coverage(self):
        from batch_layer_rows import first_difference
        a=fixture(NORMAL,'a');b=fixture(STAGGERED,'b')
        for trace in (a,b):
            for rank in trace:
                events=[]
                for index in range(2):
                    for stage in ('input','output'):
                        for call in sorted({r['call'] for r in rank['request_rows']}):
                            rows=[copy.deepcopy(r) for r in rank['request_rows'] if r['call']==call]
                            events.append(dict(index=index,site=f'layers.{index}',stage=stage,call=call,rows=rows))
                rank['layer_rows']=dict(sites=[dict(index=i,name=f'layers.{i}') for i in range(2)],events=events)
        self.assertIsNone(first_difference(a,b)['first'])
        from review_batch_no_injection import review
        changed=sum(contrast.memberships(a)[k]!=contrast.memberships(b)[k] for k in contrast.memberships(a))
        audit=[dict(rank=r,runtime_exists=False,bindings=0,observer_active=False) for r in (0,1)]
        record=dict(schema='dcat.b8.no_injection.contrast.v1',fault_installed=False,before=audit,after=audit,
            status='NO_INJECTION_EXACT_ACROSS_OBSERVED_PARTITIONS',seconds=1,baseline={'normal':a},
            phases=[dict(phase=str(i),trace=b,exact=True,positions_with_different_batch_size=changed) for i in range(3)])
        self.assertEqual(review(record)['status'],'NO_INJECTION_EXACT_ACROSS_OBSERVED_PARTITIONS')
        record['status']='PASSED'
        with self.assertRaisesRegex(ValueError,'CONCLUSION_CONTRADICTION'):review(record)
        event=next(e for e in b[1]['layer_rows']['events'] if e['index']==1 and e['stage']=='output')
        event['rows'][0]['hidden'][0]['sha256']='f'*64
        diff=first_difference(a,b)['first']
        self.assertEqual((diff['rank'],diff['layer_index'],diff['stage']),(1,1,'output'))
        b[0]['layer_rows']['events'].pop()
        with self.assertRaisesRegex(ValueError,'COVERAGE_INCOMPLETE'):first_difference(a,b)

    def test_layer_hooks_only_observe_real_tensor_outputs_and_remove_themselves(self):
        import torch
        from types import SimpleNamespace as N
        from batch_layer_rows import LayerRows
        class Layer(torch.nn.Module):
            def forward(self,hidden_states,residual=None):return hidden_states+1,hidden_states if residual is None else residual
        model=torch.nn.Module();model.layers=torch.nn.ModuleList([Layer(),Layer()])
        runner=N(model=model,input_batch=N(req_ids=['r']),requests={'r':N(prompt_token_ids=[1,2,3],output_token_ids=[],mm_features=[])})
        probe=LayerRows(runner);x=torch.arange(9).reshape(3,3).float();before=x.clone()
        y,residual=model.layers[0](hidden_states=x);z,_=model.layers[1](y,residual)
        report=probe.close();self.assertTrue(torch.equal(x,before));self.assertTrue(torch.equal(z,x+2))
        self.assertEqual([(e['index'],e['stage']) for e in report['events']],[(0,'input'),(0,'output'),(1,'input'),(1,'output')])
        self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in model.layers))
