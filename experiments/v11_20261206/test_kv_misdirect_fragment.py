import copy
import unittest
from fault_injection.b3.kv_misdirect_fragment import destination,postwrite
from fault_injection.b3.kv_slot_contract import slot_map
from test_kv_slot_contract import notice


def mapping():return slot_map(notice(),'layer.3',[12,4,2,8],[39,16,17],[9,4],6)


class KVMisdirectFragmentTests(unittest.TestCase):
    def test_actual_page_order_and_kernel_relation(self):
        m=mapping()
        self.assertEqual(destination(m,[],'in_block',17,16)['destination'],16)
        self.assertEqual(destination(m,[],'cross_block',17,36)['destination'],36)
        self.assertTrue(destination(m,[16],'in_block',17,None)['skipped'])
        self.assertEqual(destination(m,[36,37],'cross_block',17,38)['destination'],38)

    def test_physical_page_split_uses_kernel_block_relation(self):
        n=notice();n.update(allocation_block_size=8,token_start=7,token_count=3)
        m=slot_map(n,'layer.3',[24,4,2,8],[79,32,33],[18,19,8,9],10)
        self.assertEqual(destination(m,[],'cross_block',33,72)['destination'],72)
        self.assertEqual(destination(m,[],'in_block',33,32)['destination'],32)

    def test_foreign_or_held_or_wrong_first_destination_refuse(self):
        for held,relation,src,dst in (([],'cross_block',17,37),([36],'cross_block',17,36),
            ([99],'cross_block',17,36),([36,36],'cross_block',17,37),([],'in_block',16,17),
            ([],'in_block',17,None),([],'other',17,16)):
            with self.assertRaises(ValueError):destination(mapping(),held,relation,src,dst)
        m=copy.deepcopy(mapping());m['pages'].reverse()
        with self.assertRaises(ValueError):destination(m,[],'in_block',17,16)

    def test_actual_wrong_write_and_correct_postwrite_backup(self):
        w=destination(mapping(),[],'in_block',17,16)
        old=['1'*64,'2'*64];new=['3'*64,'4'*64];dest=['5'*64,'6'*64]
        values=[old,new,dest,old,new,new,dest]
        proof=postwrite(w,*values)
        self.assertFalse(proof['reader_proven']);self.assertFalse(proof['recovery_proven'])
        for i in (3,4,5,6):
            bad=copy.deepcopy(values);bad[i]=['f'*64,'e'*64]
            with self.assertRaises(ValueError):postwrite(w,*bad)
        with self.assertRaises(ValueError):postwrite(destination(mapping(),[16],'in_block',17,None),*values)
