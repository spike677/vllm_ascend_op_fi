import concurrent.futures
import copy
import types
import unittest
from unittest.mock import patch

import torch

from fault_injection.b3.environment import fingerprint
from fault_injection.b3.module_contracts import review, bind, check_bound
import test_foundation_binding as foundation_tests
from test_foundation_protocol import make
from test_contract_runtime import Round


class NestedMLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from test_runtime_candidate import Norm
        self.down_proj=Norm()

    def forward(self,x):
        return self.down_proj(x)


from test_foundation_protocol import BatchRunner
class NestedRunner(BatchRunner):
    def __init__(self):
        super().__init__()
        for layer in self.model.layers:layer.mlp=NestedMLP()


class ModuleTests(unittest.TestCase):
    def test_fault_scope_proves_active_parent_return_not_discarded_child(self):
        helper=foundation_tests.BindingTests();helper.setUp();self.addCleanup(helper.doCleanups)
        with patch('test_foundation_protocol.BatchRunner',NestedRunner):rs=helper.runtimes(1)
        r=rs[0]
        helper.together(rs,helper.envelope(rs))
        _,baseline=self.capture(r)
        self.assertIn('layers.1.mlp.down_proj',review(baseline)['sites'])
        bind(r)
        from fault_injection.b3.recipes import recipe
        name='b3.row7.mlp_contribution_loss'
        r.enable(name,'owner',1,control_contract=dict(call_id='a'*32,mode='daily',
            recipe_sha256=recipe(name)[1],members=[0],boot_ids={'0':r.boot_id}))
        r.module_contracts.begin('fault')
        output=r.runner.execute_model(types.SimpleNamespace(num_scheduled_tokens={'a':1,'b':1}))
        evidence=r.module_contracts.stop()
        self.assertEqual(set(review(evidence)['sites']),{'layers.0.mlp','layers.1.mlp'})
        self.assertTrue(torch.equal(output,torch.zeros_like(output)))
        self.assertTrue(all(t['applied']==t['consumed']>0 and t['failed']==0 for t in r.status()['targets']))
        self.assertTrue(r.clean('owner',1)['restored'])
        self.assertTrue(torch.equal(self.capture(r)[0],torch.ones_like(output)))
        bad=copy.deepcopy(evidence);bad['active_sites']=[]
        bad['sha256']=fingerprint({k:v for k,v in bad.items() if k!='sha256'})
        with self.assertRaisesRegex(ValueError,'FAULT_SCOPE_UNPROVEN'):review(bad)

    def test_chunk_residual_reads_only_x_shape_and_cannot_prove_consumption(self):
        from fault_injection.b3.contract_dataflow import DataflowIndex
        from fault_injection.b3.module_contracts import RULES
        from test_contract_dataflow import pages, tensor, op
        schema='vllm::maybe_chunk_residual(Tensor x, Tensor residual) -> Tensor'
        chunk=op(schema,'original','residual')
        chunk['inputs']={'x':[tensor('original')],'residual':[tensor('residual')]}
        add=op(str(torch.ops.aten.add.Tensor._schema),'original','sum')
        add['inputs']['other']=[tensor('residual')]
        result=DataflowIndex(pages([chunk,add]),RULES).consumers(1,stop_at_first_numeric=True)
        self.assertEqual(result['status'],'OBSERVED')
        self.assertEqual(result['consumers'][0]['copy_alias_chain'],[])
        self.assertEqual(result['consumers'][0]['consumer']['argument'],'self')
        self.assertEqual(DataflowIndex(pages([chunk]),RULES).consumers(1)['status'],'UNKNOWN')
        # Reading only residual later must not accidentally qualify x.
        add['inputs']['self']=[tensor('residual')]
        self.assertEqual(DataflowIndex(pages([chunk,add]),RULES).consumers(1)['status'],'UNKNOWN')

    def capture(self,r,counts=None):
        r.module_contracts.begin('baseline')
        result=r.runner.execute_model(types.SimpleNamespace(num_scheduled_tokens=counts or {'a':1,'b':1}))
        r.runner.sample_tokens()
        return result,r.module_contracts.stop()

    def test_actual_cpu_observer_keeps_results_rng_and_finds_numeric_readers(self):
        r=make();scheduler=types.SimpleNamespace(num_scheduled_tokens={'a':1,'b':1})
        before=r.runner.execute_model(scheduler);rng=torch.random.get_rng_state().clone()
        output,report=self.capture(r)
        self.assertTrue(torch.equal(before,output))
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
        result=review(report)
        self.assertEqual(len(result['sites']),8)
        self.assertTrue(all(v for v in result['sites'].values()))
        self.assertNotIn('pages',r.module_contracts.summary())
        self.assertEqual(r.module_contracts.page(0),report['pages'][0])
        self.assertFalse(report['qualification_granted'])

    def test_padded_rows_and_truncated_capture_are_not_bound(self):
        r=make();_,report=self.capture(r,{'a':4})
        with self.assertRaisesRegex(ValueError,'PADDED_OR_UNKNOWN_ROWS'):review(report)
        r=make();r.module_contracts.begin('baseline');r.module_contracts.observer.max_events=1
        r.runner.execute_model(types.SimpleNamespace(num_scheduled_tokens={'a':1}))
        report=r.module_contracts.stop()
        with self.assertRaisesRegex(ValueError,'INCOMPLETE'):review(report)

    def test_unknown_numeric_schema_and_modified_pages_refused(self):
        r=make();_,report=self.capture(r)
        bad=copy.deepcopy(report);bad['pages'][0]['events'][0]['frame']=800
        bad['sha256']=fingerprint({k:v for k,v in bad.items() if k!='sha256'})
        with self.assertRaisesRegex(ValueError,'PAGE_SHA'):review(bad)
        with patch('fault_injection.b3.module_contracts.RULES',()):
            with self.assertRaisesRegex(ValueError,'NUMERIC_READ_UNPROVEN'):review(report)

    def test_all_rank_binding_and_single_peer_failure_without_fault(self):
        # Real CPU model execution + actual all-rank barriers. Foundation tests
        # supply only a CPU startup-identity fixture, not deployable evidence.
        helper=foundation_tests.BindingTests();helper.setUp()
        self.addCleanup(helper.doCleanups)
        for n in (1,4,8):
            rs=helper.runtimes(n)
            self.assertTrue(all(isinstance(x,dict) for x in helper.together(rs,helper.envelope(rs))))
            with concurrent.futures.ThreadPoolExecutor(max_workers=n) as p:list(p.map(self.capture,rs))
            def call(r):
                try:return bind(r)
                except ValueError as e:return str(e)
            with concurrent.futures.ThreadPoolExecutor(max_workers=n) as p:out=list(p.map(call,rs))
            self.assertTrue(all(isinstance(x,dict) for x in out),out)
            self.assertTrue(all(r.contract_store.bindings['C02']['status']=='PASS' for r in rs))
            from test_contract_runtime import run_all
            enabled=run_all(rs)
            self.assertTrue(all(isinstance(x,dict) for x in enabled),enabled)
            def fault(r):
                r.module_contracts.begin('fault')
                output=r.runner.execute_model(types.SimpleNamespace(num_scheduled_tokens={'a':1,'b':1}))
                evidence=r.module_contracts.stop()
                self.assertTrue(review(evidence)['sites'])
                self.assertGreater(r.status()['targets'][0]['consumed'],0)
                self.assertTrue(r.clean('owner',1)['restored'])
                return output
            with concurrent.futures.ThreadPoolExecutor(max_workers=n) as p:changed=list(p.map(fault,rs))
            self.assertTrue(all(torch.equal(x,torch.ones_like(x)*(256**4)) for x in changed))
            def restored(r):
                return r.runner.execute_model(types.SimpleNamespace(num_scheduled_tokens={'a':1,'b':1}))
            with concurrent.futures.ThreadPoolExecutor(max_workers=n) as p:back=list(p.map(restored,rs))
            self.assertTrue(all(torch.equal(x,torch.ones_like(x)) for x in back))
            first=rs[0];first.model.layers[0].mlp.forward=lambda x:x
            with self.assertRaisesRegex(ValueError,'CALLABLE_CHANGED'):check_bound(first)
            self.assertEqual(first.contract_store.bindings['C01']['status'],'UNKNOWN')
        rs=helper.runtimes(2)
        helper.together(rs,helper.envelope(rs))
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as p:list(p.map(self.capture,rs))
        rs[1].module_contracts.last_report['complete']=False
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as p:out=list(p.map(call,rs))
        self.assertTrue(all(isinstance(x,str) and 'ALL_RANK_BINDING_REFUSED' in x for x in out),out)
        self.assertTrue(all(r.contract_store.bindings['C01']['status']=='UNKNOWN' for r in rs))


if __name__=='__main__':unittest.main()
