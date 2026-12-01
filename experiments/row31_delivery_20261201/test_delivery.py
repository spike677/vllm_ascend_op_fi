import json,unittest
from pathlib import Path
from row31_config import configuration
from fault_injection.quant_rows_contract import QuantRowsOptions
from demoncat.runtime.vllm_ascend.worker_extension.config import FaultConfig
from fault_injection.product_contract import PRODUCT_CANDIDATES
class Delivery(unittest.TestCase):
    def test_four_variants_contract(self):
        data=json.loads(Path(__file__).with_name('configs.json').read_text())
        self.assertEqual(len(data['configs']),4)
        for name in data['configs']:
            row=configuration(name)
            opt=QuantRowsOptions(row['mechanism'],**row['options'])
            self.assertEqual(opt.target_occurrence,'all_matching')
            self.assertIn(row['mechanism'],PRODUCT_CANDIDATES)
            number,variant=row['mechanism'].split('.',1)
            self.assertIsNotNone(FaultConfig(int(number),variant))
        self.assertFalse(data['qualification_granted'])
    def test_row34_and_arbitrary_variants_rejected(self):
        for name in ('34','34.shape_splitk_cast','offset_drop','', '31.scale_transfer_break'):
            with self.subTest(name=name),self.assertRaisesRegex(ValueError,'NOT_INCLUDED'):configuration(name)
    def test_no_options_override(self):
        with self.assertRaises(TypeError):configuration('scale_transfer_pertoken_stale',strength=2)
