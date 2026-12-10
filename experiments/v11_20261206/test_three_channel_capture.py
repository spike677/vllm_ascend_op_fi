import types
import unittest
from dataclasses import dataclass
import torch
from fault_injection.b3.three_channel_observer import ThreeChannelObserver
from test_contract_observer import ModelWithLogits, Runner


@dataclass
class PreparedLinearInput:
    quantized: object
    scale: object
    output_dtype: object


class Probe:
    def __init__(self):self.calls=0;self.error=None
    def apply(self,x):
        self.calls+=1
        if self.error is not None:raise self.error
        return torch.round(x)


class ThreeChannelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib=torch.library.Library('dcat_three_channel','DEF')
        cls.lib.define('opaque(Tensor x) -> Tensor')
        cls.probe=Probe()
        cls.lib.impl('opaque',lambda x:cls.probe.apply(x),'CPU')

    def setUp(self):
        self.probe.calls=0;self.probe.error=None
        self.model=ModelWithLogits();self.runner=Runner(self.model)
        self.observer=ThreeChannelObserver(self.model,self.runner,rank=0,
            api_targets=[(self.probe,'apply','probe.apply')])

    def call(self):
        with self.observer.scope('execute_model',(),{}):
            return torch.ops.dcat_three_channel.opaque(torch.tensor([1.2,2.7]))

    def test_reentry_no_duplicate_dispatch_and_same_rng_result(self):
        baseline=torch.ops.dcat_three_channel.opaque(torch.tensor([1.2,2.7]));self.probe.calls=0
        rng=torch.get_rng_state().clone();self.observer.install()
        result=self.call();self.observer.remove()
        self.assertTrue(torch.equal(result,baseline));self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertEqual(self.probe.calls,1)
        ops=[e for e in self.observer.events if e['kind']=='operator']
        self.assertEqual(sum(e['name']=='aten::round' for e in ops),1)
        inner=next(e for e in ops if e['name']=='aten::round')
        self.assertIsNotNone(inner['parent_api_call'])
        self.assertTrue(self.observer.page()['complete']);self.assertNotIn('apply',vars(self.probe))

    def test_no_reentry_duplicate_when_mode_already_present(self):
        self.observer.install()
        with self.observer.scope('execute_model',(),{}):self.probe.apply(torch.ones(2))
        self.observer.remove()
        self.assertEqual(sum(e.get('name')=='aten::round' for e in self.observer.events),1)

    def test_first_error_preserved_no_replay_and_remove(self):
        first=RuntimeError('FIRST');self.probe.error=first;self.observer.install()
        try:
            with self.assertRaises(RuntimeError) as caught:self.call()
            self.assertIs(caught.exception,first);self.assertEqual(self.probe.calls,1)
        finally:self.observer.remove();self.probe.error=None
        self.assertNotIn('apply',vars(self.probe));self.assertEqual(self.observer.local.api_calls,[])

    def test_prepared_fields_join_storage_not_object_name(self):
        x=torch.ones(2,4);s=torch.ones(2)
        packet=PreparedLinearInput(x,s,torch.float32)
        a=self.observer.fields(packet);b=self.observer.fields(x)
        self.assertEqual(a['fields']['quantized'][0]['storage_id'],b[0]['storage_id'])
        self.assertNotEqual(a['fields']['scale'][0]['storage_id'],b[0]['storage_id'])
        self.assertEqual(a['missing'],[])

    def test_cached_reference_and_missing_api_are_not_claimed(self):
        cached=self.probe.apply
        self.observer.api_targets.append((self.probe,'absent','missing'))
        self.observer.install()
        with self.observer.scope('execute_model',(),{}):cached(torch.ones(1))
        self.observer.remove()
        self.assertFalse(any(e['channel']=='python_api_wrapper' for e in self.observer.events))
        self.assertEqual(self.observer.api_inventory[-1]['status'],'UNRESOLVED')

    def test_budget_and_foreign_owner_never_change_result_or_overwrite_owner(self):
        self.observer.max_events=1;self.observer.install()
        result=self.call();foreign=lambda x:x;self.probe.apply=foreign
        try:
            with self.assertRaisesRegex(ValueError,'OWNER_CHANGED'):self.observer.remove()
            self.assertIs(self.probe.apply,foreign)
            self.assertTrue(torch.equal(result,torch.tensor([1.,3.])))
            self.assertFalse(self.observer.page()['complete'])
        finally:del self.probe.apply


if __name__=='__main__':unittest.main()
