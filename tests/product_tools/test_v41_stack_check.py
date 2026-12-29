"""No installed framework, mount, credential or model is needed for these cases."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

from fault_injection.b3 import service_v41_stack as stack
from fault_injection.b3.service_moe_sources import SOURCES


class V41Stack(unittest.TestCase):
    def setUp(self):
        self.target=stack.upstream()['files']
        plan=json.loads(Path(stack.__file__).with_name('projection_targets.json').read_bytes())
        self.metadata=plan['models']['v41']['metadata']
        self.reference={'vllm/'+k:v for k,v in stack.CORE_032.items()}
        self.reference.update({k.replace('.','/')+'.py':v for k,v in SOURCES['v41'].items()})

    def inspect(self,source,model):
        result=stack.compare(source,model,self.metadata)
        for key in ('devices_used','qualification_granted','write_authorized','weights_verified',
                    'actual_routing_proven','recovery_proven','runner_bound','site_confirmed'):
            self.assertIs(result[key],False)
        return result

    def test_upstream_and_community_do_not_approve_the_local_stack(self):
        report=self.inspect(self.target,self.metadata)
        self.assertEqual(report['model'],'PUBLIC_1214_METADATA')
        self.assertEqual(report['core'],'UPSTREAM_034_CORE_READ_ONLY')
        self.assertEqual(report['runner_candidate'],'v2')
        self.assertEqual(report['compared_034']['all']['matching'],49)
        self.assertEqual([report['reference_032'][x]['matching'] for x in ('control','experts')],[0,2])

    def test_old_runner_and_new_config_cannot_mask_mixed_moe(self):
        old=self.inspect(self.reference,stack.REFERENCE_1017)
        self.assertEqual(old['core'],'REFERENCE_032_CORE')
        self.assertIsNone(old['runner_candidate'])
        self.assertEqual(old['model'],'REFERENCE_1017_METADATA')
        self.assertTrue(all(x['exact'] for x in old['reference_032'].values()))
        wrong='vllm_ascend/ops/fused_moe/routed_experts.py'
        new=dict(self.target)
        new[wrong]=self.reference[wrong]
        report=self.inspect(new,self.metadata)
        self.assertTrue(report['compared_034']['control']['exact'])
        self.assertEqual(report['compared_034']['experts']['changed'],[wrong])
        self.assertFalse(report['compared_034']['dispatch']['exact'])
        new.pop('vllm/v1/engine/core.py')
        self.assertEqual(self.inspect(new,self.metadata)['core'],'UNREVIEWED_CORE_READ_ONLY')

    def test_shared_config_ambiguous_or_inconsistent_metadata(self):
        self.assertEqual(self.metadata['config.json'],stack.REFERENCE_1017['config.json'])
        for doc in ({},{'config.json':self.metadata['config.json']},
                    {**self.metadata,'model.safetensors.index.json':'f'*64},
                    {**self.metadata,**stack.REFERENCE_1017}):
            report=self.inspect(self.target,doc)
            self.assertEqual(report['model'],'UNVERIFIED_METADATA')
            self.assertIn('VERIFY_TARGET_METADATA',report['required_next'])

    def test_files_are_read_only_and_an_unknown_file_is_never_executed(self):
        with tempfile.TemporaryDirectory() as path:
            root=Path(path)
            file=root/'v1/engine/core.py'
            file.parent.mkdir(parents=True)
            file.write_text('raise RuntimeError("not imported")',encoding='utf-8')
            (root/'weights.safetensors').write_text('ignored',encoding='utf-8')
            with patch('fault_injection.b3.service_projection_plan.installed',
                       return_value=('x',{'models':{'v41':{'metadata':self.metadata}}})):
                result=stack.inspect(vllm=root,ascend=root,model=root)
            self.assertEqual(len(result['source_sha256']),1)
            self.assertEqual(result['compared_034']['control']['changed'],['vllm/v1/engine/core.py'])
            self.assertNotIn('weights.safetensors',json.dumps(result))
            self.assertNotIn(str(root),json.dumps(result))
            self.assertEqual(result['errors']['vllm_ascend/platform.py'],'MISSING')
            self.assertEqual(stack._measure(root,'../')[1],'OUTSIDE_OR_NONFILE')
            with patch.object(stack,'RESOURCE_SHA','0'*64):
                with self.assertRaisesRegex(ValueError,'V41_UPSTREAM_RECORD'):
                    stack.upstream()
