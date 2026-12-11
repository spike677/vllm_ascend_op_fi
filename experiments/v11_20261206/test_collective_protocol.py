import unittest
import types
import torch
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
from fault_injection.b3 import collective_protocol as protocol
from fault_injection.b3.component_registry import ComponentRegistry
from fault_injection.b3.component_rules import REGISTRY
from fault_injection.b3.recipes import recipe


def make():
    def all_reduce(self,value):return value
    def out(self,value):return self.device_communicator.all_reduce(value)
    coord=type('GroupCoordinator',(),dict(__module__='vllm.distributed.parallel_state',all_reduce=all_reduce,_all_reduce_out_place=out))
    comm=type('NPUCommunicator',(),dict(__module__='vllm_ascend.distributed.device_communicators.npu_communicator',all_reduce=all_reduce))
    group=coord();group.ranks=[2,5];group.world_size=2;group.rank_in_group=1;group.device_group=object()
    group.device_communicator=comm();group.device_communicator.device_group=group.device_group;group.device_communicator.world_size=2
    runner=NS(vllm_config=NS(model_config=NS(enforce_eager=True,dtype=torch.bfloat16),parallel_config=NS(enable_dbo=False),speculative_config=None))
    return NS(source=Mock(return_value={})),runner,group


class CollectiveProtocolTests(unittest.TestCase):
    def test_source_pinned_initialization_patch_preserves_inherited_reduction(self):
        reg,runner,group=make();base=type(group)
        cls=type('GroupCoordinatorPatch',(base,),dict(__module__='vllm_ascend.patch.worker.patch_distributed'))
        patched=cls();patched.__dict__.update(group.__dict__)
        protocol.check(reg,runner,patched,actual_group=patched)
        self.assertEqual(reg.source.call_count,6)
        cls.all_reduce=lambda self,x:x
        with self.assertRaisesRegex(ValueError,'REDUCTION_OVERRIDE'):protocol.check(reg,runner,patched,actual_group=patched)

    def test_source_supplement_is_exact_image_and_keeps_existing_pins(self):
        from fault_injection.b3.component_source_repairs import SOURCES,supplement
        for image,additions in SOURCES.items():
            original={'sources':{'existing.py':'f'*64}};updated=supplement(image,original)
            self.assertEqual(original,{'sources':{'existing.py':'f'*64}})
            self.assertEqual(updated['sources']['existing.py'],'f'*64)
            for name,digest in additions.items():self.assertEqual(updated['sources'][name],digest)
            first=next(iter(additions))
            with self.assertRaisesRegex(ValueError,'CONFLICT'):supplement(image,{'sources':{first:'bad'}})
        self.assertEqual(supplement('foreign',{'sources':{}}),{'sources':{}})
        self.assertIsNone(supplement('foreign',None))
        self.assertEqual(supplement('foreign',{'roles':{}}),{'roles':{}})

    def test_actual_noncontiguous_tp_members_and_inherited_communicator(self):
        reg,runner,group=make();protocol.check(reg,runner,group,actual_group=group)
        self.assertEqual(reg.source.call_count,5)
        # 0.26 inherits its standard reduction; a normal inherited bound method is valid.
        base=type('Base',(),dict(all_reduce=type(group.device_communicator).all_reduce))
        cls=type('NPUCommunicator',(base,),dict(__module__=type(group.device_communicator).__module__))
        old=group.device_communicator;group.device_communicator=cls();group.device_communicator.__dict__.update(old.__dict__)
        protocol.check(reg,runner,group,actual_group=group)

    def test_wrong_group_missing_peer_alternative_branch_and_patched_callable_reject(self):
        for case in ('actual','members','duplicate','local','process_group','size','quantized','custom','dbo','speculative','dtype','eager','wrapper','foreign','source'):
            with self.subTest(case=case):
                reg,runner,group=make();actual=group
                if case=='actual':actual=object()
                if case=='members':group.ranks=[2]
                if case=='duplicate':group.ranks=[2,2]
                if case=='local':group.rank_in_group=2
                if case=='process_group':group.device_communicator.device_group=object()
                if case=='size':group.device_communicator.world_size=4
                if case=='quantized':group.device_communicator.quantized_ar=object()
                if case=='custom':group.device_communicator.ca_comm=object()
                if case=='dbo':runner.vllm_config.parallel_config.enable_dbo=True
                if case=='speculative':runner.vllm_config.speculative_config=object()
                if case=='dtype':runner.vllm_config.model_config.dtype=torch.float16
                if case=='eager':runner.vllm_config.model_config.enforce_eager=False
                if case=='wrapper':group.all_reduce=types.MethodType(lambda self,x:x,group)
                if case=='foreign':group.device_communicator=NS()
                if case=='source':reg.source.side_effect=ValueError('SOURCE_CHANGED')
                with self.assertRaises(ValueError):protocol.check(reg,runner,group,actual_group=actual)

    def test_same_exact_variant_preflight_for_both_models_and_images(self):
        for digest,rules in REGISTRY['images'].items():
            for module,name in (('glm4','Glm4ForCausalLM'),('deepseek_v2','DeepseekV2ForCausalLM')):
                cls=type(name,(),dict(__module__='vllm.model_executor.models.'+module));key=cls.__module__+'.'+name
                decl=rules['model_role_wiring'][key]['tp.collective_buffers']
                ref=next(r for r in decl['source_evidence'] if r['path']=='vllm/model_executor/models/'+module+'.py')
                reg=ComponentRegistry(digest,model=cls(),runner=NS())
                with patch.object(reg,'source',return_value=dict(path=ref['path'],sha256=ref['sha256'])),patch('fault_injection.b3.collective_protocol.check') as live:
                    for suffix in ('entry','native'):
                        definition=recipe('b3.row38.communication_quant.'+suffix)[0]
                        result=reg.preflight(definition,[('@tp',object())]);self.assertTrue(result['eligible_for_role_trial'])
                        with self.assertRaisesRegex(ValueError,'TARGET_CHANGED'):reg.preflight(definition,[])
                    self.assertEqual(live.call_count,2)
                    with self.assertRaisesRegex(ValueError,'VARIANT_COMPOSITION'):reg.preflight(dict(name='foreign',scope='tp.collective_buffers'),[('@tp',object())])

    def test_existing_model_communication_role_has_static_gate(self):
        for rules in REGISTRY['images'].values():
            for name in rules['model_types']:
                self.assertIn('tp.collective_buffers',rules['model_role_wiring'][name])
