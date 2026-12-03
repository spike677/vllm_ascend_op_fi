import ast
import base64
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import start_b1


class B1Transfer(unittest.TestCase):
    def test_payload_containing_placeholder_is_not_replaced(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)
            payload=base64.b64decode('ASHAAAAA')
            (root/'input.tar.gz').write_bytes(payload)
            record=dict(archive_sha256=hashlib.sha256(payload).hexdigest(),status='PREPARED_NO_NPU_STARTED')
            (root/'prepare.json').write_text(json.dumps(record))
            gate=root/'gate.json'
            gate.write_text(json.dumps(dict(status='P5_B_DELIVERY_VERIFIED',chains_reviewed=49)))
            def remote(args,**kwargs):
                code=ast.parse(kwargs['input'])
                assignment=next(n for n in code.body if isinstance(n,ast.Assign) and n.targets[0].id=='raw')
                self.assertEqual(base64.b64decode(ast.literal_eval(assignment.value.args[0])),payload)
                return SimpleNamespace(returncode=0,stdout='{"root":"test-only","pid":0}',stderr='')
            with patch.object(start_b1.subprocess,'run',side_effect=remote):
                result=start_b1.launch(root,gate)
            self.assertEqual(result['status'],'LAUNCHED')
            self.assertEqual(result['archive_sha256'],record['archive_sha256'])

    def test_incomplete_p5b_never_calls_remote(self):
        with TemporaryDirectory() as temp:
            gate=Path(temp)/'gate.json'
            gate.write_text(json.dumps(dict(status='P5_B_DELIVERY_VERIFIED',chains_reviewed=48)))
            with patch.object(start_b1.subprocess,'run') as remote:
                with self.assertRaisesRegex(ValueError,'B1_REQUIRES_COMPLETED_P5_B'):
                    start_b1.launch(temp,gate)
                remote.assert_not_called()
