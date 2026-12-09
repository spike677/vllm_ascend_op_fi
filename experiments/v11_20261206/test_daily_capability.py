import json
import types
import unittest
from unittest.mock import patch
import torch
from fault_injection.b3.daily_policy import source_warning
from fault_injection.b3.effect_changes import EffectChanges
from fault_injection.b3.target_filter import select
from fault_injection.b3.runtime import reads_numeric_values, Consumption
import test_runtime_candidate as fixtures
from test_verified_control import Backend


class DailyCapabilityTests(unittest.TestCase):
    def make(self):
        return fixtures.RuntimeCandidateTests().make(members=(0, 1))

    def test_source_warning_only_daily_without_contract_store(self):
        for mode, store, expected in [('daily',None,True),('acceptance',None,False),('daily',object(),False)]:
            runtime=types.SimpleNamespace(mode=mode,contract_store=store)
            self.assertEqual(source_warning(runtime,'quant.dynamic',dict(actual='new',expected='old')),expected)
            if expected:self.assertEqual(runtime.daily_warnings[0]['actual_sha256'],'new')

    def test_filter_is_intersection_of_discovered_layer_and_glob(self):
        pairs=[(f'model.layers.{i}.{role}',object()) for i in range(5) for role in ('input_layernorm','mlp')]
        result=select(pairs,dict(layers='0-3',module_glob='*.input_layernorm'))
        self.assertEqual(len(result),4)
        self.assertTrue(all(pair in pairs for pair in result))
        for invalid in ({'layers':'3-1'},{'layers':'-1'},{'module_glob':'missing.*'},{'force':True}):
            with self.assertRaises(ValueError):select(pairs,invalid)

    def test_filtered_runtime_changes_only_one_discovered_layer_and_restores(self):
        r=self.make();step=types.SimpleNamespace(num_scheduled_tokens={'r':1})
        baseline=r.runner.execute_model(step)
        r.enable('b3.row18.norm_output','owner',1,target_filter=dict(layers='0',module_glob='*.input_layernorm'))
        changed=r.runner.execute_model(step)
        self.assertTrue(torch.equal(changed,baseline*256))
        self.assertEqual(len(r.targets),1)
        target=r.status()['targets'][0]
        self.assertEqual(target['applied'],target['consumed'])
        self.assertGreater(target['effect'][0]['changed_elements'],0)
        r.clean('owner',1)
        self.assertTrue(torch.equal(r.runner.execute_model(step),baseline))
        self.assertEqual(r.audit()['pending'],0)

    def test_summary_totals_nonfinite_and_bounded_samples_without_rng_change(self):
        c=EffectChanges();a=torch.arange(100,dtype=torch.float32);b=a*2
        b[1]=float('nan');b[2]=float('inf');b[3]=-float('inf')
        rng=torch.get_rng_state().clone()
        for frame in range(10):c.observe('layer',a,b,frame=frame,request_ids=['r'])
        row=c.report('layer')[0]
        self.assertEqual(row['calls'],10);self.assertEqual(row['elements'],1000)
        self.assertEqual(row['finite_to_nan'],10)
        self.assertEqual(row['finite_to_positive_inf'],10)
        self.assertEqual(row['finite_to_negative_inf'],10)
        self.assertEqual(row['max_abs_diff_finite'],99)
        self.assertLessEqual(len(row['samples']),4)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        json.dumps(row,allow_nan=False)
        self.assertEqual(len(c.rows),1)

    def test_record_stream_is_not_a_numeric_reader(self):
        self.assertFalse(reads_numeric_values('aten::record_stream'))

    def test_unknown_op_is_recorded_without_consumption(self):
        r=self.make();r.enable('b3.row18.norm_output','o',1)
        value=torch.ones(8);r.pending[value.untyped_storage().data_ptr()]=(0,value)
        # sin is deliberately not a reviewed daily reader.
        with Consumption(r):result=torch.sin(value)
        self.assertTrue(torch.equal(result,torch.sin(value)))
        self.assertEqual(int(r.counts[0,1]),0)
        self.assertTrue(any(w['code']=='UNKNOWN_OPERATOR_OBSERVED' for w in r.daily_warnings))

    def test_post_hook_exception_returns_real_result_and_requests_standard_clean(self):
        r=self.make();step=types.SimpleNamespace(num_scheduled_tokens={'r':1})
        baseline=r.runner.execute_model(step);r.enable('b3.row18.norm_output','o',1)
        with patch.object(r,'_replace_impl',side_effect=ValueError('injected-hook-error')):
            result=r.runner.execute_model(step)
        self.assertTrue(torch.equal(result,baseline))
        self.assertEqual(r.auto_clean_pending,'injected-hook-error')
        self.assertFalse(r.quarantined)
        self.assertTrue(r.clean('o',1)['restored'])
        self.assertTrue(torch.equal(r.runner.execute_model(step),baseline))

    def test_daily_rank_metadata_failure_keeps_real_model_call(self):
        r=self.make();step=types.SimpleNamespace(num_scheduled_tokens={'r':1})
        baseline=r.runner.execute_model(step);r.enable('b3.row18.norm_output','o',1)
        exchange=r.exchange
        r.exchange=lambda value:[dict(row,generation=100) for row in exchange(value)]
        result=r.runner.execute_model(step)
        self.assertTrue(torch.equal(result,baseline));self.assertTrue(r.auto_clean_pending)
        r.exchange=exchange;r.clean('o',1)

    def test_quant_post_operation_error_returns_completed_result_once(self):
        from fault_injection.b3.quant import DailyQuantMode
        import test_quant
        x=torch.ones((1,4));expected=test_quant.dynamic_quant(x)
        r=types.SimpleNamespace(mode='daily',contract_store=None,recipe={'kind':'quant','handler':'requant'},
            indices={'site':0},counts=torch.zeros((1,3),dtype=torch.int64),request_ids=['r'],failure=None)
        mode=DailyQuantMode(r,'site',x);calls=[]
        class Operator:
            _schema=torch.ops.b3_quanttest.npu_dynamic_quant.default._schema
            def __call__(self,*args,**kwargs):calls.append(1);return expected
        with patch.object(mode,'replace_pair',side_effect=ValueError('post-operation-failure')):
            result=mode.__torch_dispatch__(Operator(),(),(x,),{})
        self.assertIs(result,expected);self.assertEqual(calls,[1])
        self.assertEqual(r.auto_clean_pending,'post-operation-failure')

    def test_v2_bad_row_evidence_preserves_genuine_business_result_and_cleans(self):
        import test_runner_adapters as adapters
        r=adapters.make(size=2,exchange=lambda row:[dict(row,rank=i) for i in (0,1)],mode='daily')
        step=types.SimpleNamespace(num_scheduled_tokens={'r':1})
        r.runner.execute_model(step);baseline=r.runner.sample_tokens()
        r.enable('b3.row18.norm_output','o',1)
        r.runner.break_rows=True
        r.runner.execute_model(step);result=r.runner.sample_tokens()
        self.assertTrue(torch.equal(result,baseline))
        self.assertTrue(r.auto_clean_pending);self.assertFalse(r.quarantined)
        r.runner.break_rows=False
        self.assertTrue(r.clean('o',1)['restored'])



class DailyHealthTests(unittest.IsolatedAsyncioTestCase):
    async def test_normal_clean_checks_baseline_and_zero_audit(self):
        b=Backend();c=b.control()
        self.assertEqual((await c.command('enable',dict(name='n0')))['exit_code'],0)
        result=await c.command('clean',{})
        self.assertEqual(result['exit_code'],0,result)
        self.assertTrue(result['health_check']['bitwise_proven'])
        self.assertIn('restored',b.calls);self.assertIsNone(b.owner)

    async def test_bitwise_mismatch_isolates_but_health_only_accepts_finite(self):
        for method,exit_code in [('bitwise',5),('finite_health',0)]:
            b=Backend();original=b.plan
            b.plan=lambda name:dict(original(name),recovery_check=method)
            c=b.control();await c.command('enable',dict(name='n0'))
            b.restore_differs=True;result=await c.command('clean',{})
            self.assertEqual(result['exit_code'],exit_code,result)
            if exit_code==0:self.assertFalse(result['health_check']['bitwise_proven'])

    async def test_health_only_still_rejects_nonfinite(self):
        b=Backend();original=b.plan;b.plan=lambda name:dict(original(name),recovery_check='finite_health')
        c=b.control();await c.command('enable',dict(name='n0'))
        run=b.run
        async def nonfinite(phase,*args):
            value=await run(phase,*args)
            if phase=='restored':value['nonfinite']=True
            return value
        b.run=nonfinite
        result=await c.command('clean',{})
        self.assertEqual(result['exit_code'],5)

