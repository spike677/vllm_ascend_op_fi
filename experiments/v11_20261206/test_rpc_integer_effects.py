import asyncio, types, unittest
from unittest.mock import patch
import torch
from dcatpfi_tools.b3_rpc import engine_rpc, timeout_for
from fault_injection.b3.effect_changes import EffectChanges

class RpcTests(unittest.IsolatedAsyncioTestCase):
    async def test_boundaries_and_unchanged_call(self):
        for action in ('bootstrap','enable','clean','rollback_if_owner'):
            self.assertEqual(timeout_for(action),180)
        self.assertEqual(timeout_for('audit'),30)
        calls=[]
        async def call(method,args):calls.append((method,args));return ['receipt']
        self.assertEqual(await engine_rpc(types.SimpleNamespace(collective_rpc=call),'enable',{'x':1}),['receipt'])
        self.assertEqual(calls,[('demoncat_b3',('enable',{'x':1}))])
    async def test_timeout_has_phase_and_no_retry(self):
        calls=[]
        async def call(method,args):calls.append(args);raise asyncio.TimeoutError()
        with self.assertRaisesRegex(TimeoutError,'B3_WORKER_RPC_TIMEOUT:enable:180s'):
            await engine_rpc(types.SimpleNamespace(collective_rpc=call),'enable',{})
        self.assertEqual(len(calls),1)

class IntegerEffectsTests(unittest.TestCase):
    def test_all_int8_values_exact_without_nonfinite_device_predicates(self):
        a=torch.arange(-128,128,dtype=torch.int16).to(torch.int8);b=a.bitwise_xor(128-256)
        c=EffectChanges()
        with patch.object(torch,'isposinf',side_effect=AssertionError('integer fallback')):
            c.observe('w',a,b,frame=1,request_ids=[])
        row=c.report('w')[0]
        self.assertEqual(row['changed_elements'],256);self.assertEqual(row['finite_pair_elements'],256)
        self.assertEqual(row['max_abs_diff_finite'],128)
        for key in ('before_nonfinite','after_nonfinite','finite_to_nan','finite_to_positive_inf','finite_to_negative_inf'):
            self.assertEqual(row[key],0)
    def test_float_nonfinite_counts_preserved(self):
        c=EffectChanges();a=torch.tensor([1.,2.,3.,float('nan')]);b=torch.tensor([float('nan'),float('inf'),-float('inf'),float('nan')])
        c.observe('a',a,b,frame=1,request_ids=[]);row=c.report('a')[0]
        self.assertEqual(row['changed_elements'],3)
        for key in ('finite_to_nan','finite_to_positive_inf','finite_to_negative_inf'):self.assertEqual(row[key],1)
