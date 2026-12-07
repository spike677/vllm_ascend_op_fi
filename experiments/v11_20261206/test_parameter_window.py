import ast
import copy
import pathlib
import unittest
from contract_b_parameter_cases import recovery


class ParameterWindowTests(unittest.TestCase):
    def test_recovery_requires_fault_bytes_and_exact_original_snapshot(self):
        before=[dict(rank=r,ok=True,value=dict(snapshots=[dict(bytes=32,before_sha256='a'*64,fault_sha256='b'*64)],vocabulary_guards={})) for r in (0,1)]
        after=dict(ranks=[dict(rank=r,ok=True,value=dict(restored=True,snapshots=[dict(bytes=32,before_sha256='a'*64,restored_sha256='a'*64)])) for r in (0,1)])
        recovery(before,after)
        bad=copy.deepcopy(after);bad['ranks'][1]['value']['snapshots'][0]['restored_sha256']='b'*64
        with self.assertRaisesRegex(AssertionError,'BYTES_NOT_RESTORED'):recovery(before,bad)
        before[1]['value']['snapshots']=[];after['ranks'][1]['value']['snapshots']=[]
        with self.assertRaises(AssertionError):recovery(before,after)
        before[1]['value']['vocabulary_guards']={'head':'TARGET_VOCAB_ROWS_OWNED_BY_OTHER_RANK'};recovery(before,after)

    def test_parameter_window_preserves_group_order_and_private_probe_precedes_binding(self):
        path=pathlib.Path(__file__).with_name('contract_b_parameter_window.py');source=path.read_text()
        ast.parse(source)
        self.assertLess(source.index("control('quant_contract_bind')"),source.index("rpc('parameter_contract_start'"))
        self.assertLess(source.index("control('parameter_contract_probe')"),source.index("control('parameter_contract_bind')"))
        self.assertIn("allowed==set(NAMES)|set(MODULE_NAMES)|set(QUANT_NAMES)",source)

if __name__=='__main__':unittest.main()
