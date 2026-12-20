"""Run the actual sealed task selection before an image or device is required."""
import ast
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from tools.service_validation.visual_cases import require
from dcatpfi_tools import service_dedicated_worker as worker


HERE=Path(__file__).resolve().parents[2]/'tools'/'service_validation'
PROTOCOLS=('q4-dp-text','q4-dp-cache','q4-dp-roles','q4-dp-attention')


def select(profile,env):
    code=(HERE/'dedicated_trial.py').read_text(encoding='utf-8')
    body=ast.parse(code).body
    start=next(i for i,v in enumerate(body) if isinstance(v,ast.Assign)
               and getattr(v.targets[0],'id',None)=='TEXT_TASKS')
    stop=next(i for i,v in enumerate(body) if isinstance(v,ast.Assign)
              and getattr(v.targets[0],'id',None)=='API_COUNT')
    scope=dict(PROFILE=profile,os=os,require=require,V41=False)
    with patch.dict(os.environ,DCAT_DEDICATED_TASK=env):
        exec(compile(ast.Module(body[start:stop],[]),'dedicated_trial.py','exec'),scope)
        if scope['DP_TEXT']:
            assert worker.dp_text() and worker.local_adapter() is scope['local_text']
        return scope


class ProfileTest(unittest.TestCase):
    def test_sealed_pairs(self):
        for p in PROTOCOLS:
            profile=dict(model='q4',operation='dedicated-visual',protocol=p,api_count=1)
            with self.subTest(protocol=p):
                z=select(profile,p)
                self.assertTrue(z['DP_TEXT'])
                self.assertEqual(z['DP_CACHE'],p=='q4-dp-cache')
                self.assertEqual(z['DP_ROLES'],p=='q4-dp-roles')
                self.assertEqual(z['DP_ATTENTION'],p=='q4-dp-attention')
                self.assertEqual(set(z['PRODUCTION_NAMES']),set(z['local_text'].NAMES))
                self.assertIn('"$protocol" == '+p,(HERE/'dedicated_entry.sh').read_text(encoding='utf-8'))
            for wrong in ('',*PROTOCOLS,'tp-sum'):
                if p!=wrong:
                    with self.assertRaisesRegex(ValueError,'TEXT_TASK'):
                        select(profile,wrong)
            with self.assertRaisesRegex(ValueError,'TEXT_TASK'):
                select(dict(profile,protocol='foreign'),p)
            with self.assertRaisesRegex(ValueError,'TEXT_PROFILE'):
                select(dict(profile,api_count=2),p)
            if p!='q4-dp-text':
                with self.assertRaisesRegex(ValueError,'TEXT_NO_GRANT'):
                    select(dict(profile,text_control='no-grant.1'),p)
