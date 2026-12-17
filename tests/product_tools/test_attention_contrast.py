"""Regression checks for static image isolation and paired device summaries."""
from importlib.metadata import EntryPoint
from pathlib import Path
import hashlib
import json
import unittest

from static_image import prepare, read_only_args
from attention_contrast import summarize


class Startup(unittest.TestCase):
    def test_read_only_reference_stacks(self):
        for v41 in (True,False):
            args = read_only_args(v41)
            def option(k):
                self.assertEqual(args.count(k),1)
                return args[args.index(k)+1]
            self.assertEqual(option('--tensor-parallel-size'),'8')
            self.assertEqual(option('--worker-extension-cls'),'dcatpfi_tools.service_discovery.ReadOnlyWorker')
            self.assertEqual(option('--middleware'),'dcatpfi_tools.service_discovery.Discovery')
            self.assertEqual('--enable-expert-parallel' in args,v41)
            self.assertEqual('--enable-prefix-caching' in args,not v41)
            self.assertEqual('--async-scheduling' in args,not v41)
            self.assertEqual(option('--max-num-seqs'),'16' if v41 else '8')
            self.assertNotIn('dcatpfi_service',' '.join(args))
            self.assertIn('--enforce-eager',args)
            if v41:
                self.assertEqual(option('--data-parallel-size'),'1')
                self.assertIn('--no-async-scheduling',args)
                self.assertIn('--no-enable-prefix-caching',args)

    def test_exclusion_even_in_explicit_list(self):
        eps = [EntryPoint('ascend','vllm_ascend:register','vllm.platform_plugins'),
               EntryPoint('ascend_model','vllm_ascend.models:register','vllm.general_plugins'),
               EntryPoint('dcatpfi_service','dcatpfi_tools.service_native:register','vllm.general_plugins'),
               EntryPoint('renamed','dcatpfi_tools.service_native:register','vllm.general_plugins')]
        for env in ({}, {'VLLM_PLUGINS':'ascend,ascend_model,dcatpfi_service,renamed'}):
            self.assertEqual(prepare(env,eps), ['ascend','ascend_model'])
            self.assertEqual(env['VLLM_PLUGINS'],'ascend,ascend_model')
        for key in ('DCAT_SERVICE_TRIAL_FILE','DCAT_SERVICE_ENABLED','DCAT_SERVICE_SOCKET'):
            with self.assertRaisesRegex(ValueError,'STATIC_CONTROL_ENV'):
                prepare({key:'1'},eps)
        env={'VLLM_PLUGINS':'dcatpfi_service'}
        self.assertEqual(prepare(env,eps),[])
        self.assertTrue(env['VLLM_PLUGINS'])


class Survey(unittest.TestCase):
    def test_archived_unarmed_and_corruptions(self):
        root = Path(__file__).resolve().parents[2]/'docs/v1.1-20261206/entry-audit-20261207/v4-blue-20261214/service20'
        for model,tag in (('q4','qatt39'),('v41','vatt41')):
            with self.subTest(tag=tag):
                path=root/(tag+'-review.json')
                receipt=json.loads(path.read_bytes())
                expected=json.loads((root/(tag+'-contrast.json')).read_bytes())
                self.assertEqual(expected.pop('source'),path.name)
                self.assertEqual(expected.pop('sha256'),hashlib.sha256(path.read_bytes()).hexdigest())
                self.assertEqual(summarize(receipt,model),expected)
                receipt['attention']['samples'][0]['steps']['1'][0]['rank']=0
                with self.assertRaisesRegex(ValueError,'SURVEY_OWNER'):
                    summarize(receipt,model)
                receipt=json.loads(path.read_bytes())
                p=receipt['attention']['pairs'][0]
                p['same_operands']=not p['same_operands']
                with self.assertRaisesRegex(ValueError,'SURVEY_PAIRING'):
                    summarize(receipt,model)
                receipt['attention']['injections']=1
                with self.assertRaisesRegex(ValueError,'SURVEY_SCOPE'):
                    summarize(receipt,model)
