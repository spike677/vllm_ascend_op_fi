"""Render each resolvable public service variant through the actual CLI."""
from types import SimpleNamespace
import unittest

from dcatpfi_tools.b3_cli import render
from dcatpfi_tools.b3_public_names import service_public_names
from fault_injection.b3.service_catalogue import CONTRACTS, describe


class Show(unittest.TestCase):
    def test_each_installed_contract(self):
        seen=set()
        for public,meta in service_public_names().items():
            name=meta['internal_name']
            if name not in CONTRACTS:
                continue
            self.assertNotIn(name,seen)
            seen.add(name)
            for model in ('q4','v41'):
                with self.subTest(model=model,public=public):
                    site='language_model.lm_head' if name.startswith(('b3.row12.','b3.row19.')) else 'model.layers.2.target'
                    recipe=describe(name,model,site)
                    value=dict(recipe=recipe,supported=True,targets=[dict(name=site)],
                               environment=dict(state='available_unvalidated',environment_sha256='b'*64))
                    receipt=dict(exit_code=0,source_metadata=meta,ranks=[dict(rank=r,value=value) for r in (0,1)])
                    lines=render(SimpleNamespace(verb='show',name=public),receipt)
                    self.assertIn(public,lines[0])
                    self.assertIn(recipe['relation'],lines[1])
                    self.assertIn('1 个位置',lines[2])
                    self.assertIn('未验证',lines[3])
                    if name=='b3.row23.nonfinite_projection':
                        self.assertIn('投影非有限值',lines[0])
                        self.assertIn('正无穷',lines[1])
                        self.assertIn('投影输出',lines[2])
                        self.assertIn('词表投影' if model=='q4' else '共享专家',lines[1])
                    if name=='b3.row19.accumulation_precision':
                        self.assertIn('词表投影逆序累加',lines[0])
                        self.assertIn('32',lines[1])
                        self.assertIn('词表投影',lines[2])
                    if name=='b3.row12.vocabulary_collapse':
                        self.assertIn('词表映射坍塌',lines[0])
                        self.assertIn('词表投影',lines[2])
        self.assertEqual(seen,set(CONTRACTS))
