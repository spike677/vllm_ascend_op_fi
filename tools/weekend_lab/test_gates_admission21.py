"""Negative checks for evidence joining. These fixtures never start a service."""
import copy
import unittest
from gates_admission21 import case_passed, ROOT, read, receipt, documented_command, load_result


class Gate(unittest.TestCase):
    def test_missing_load_evidence(self):
        self.assertIs(load_result('q4',{},None),False)
        self.assertIsNone(load_result('v41',{},None))

    def test_current_entry(self):
        for model, rev, capacity in [('q4','n2',8),('v41','vn2',1)]:
            args=documented_command((ROOT/'native-dev5.md').read_text(encoding='utf8'),model,capacity)
            self.assertEqual(args,receipt(rev)['native_preflight']['launch'])

    def test_exact_evidence(self):
        item=receipt('n2')['validated'][0]
        entry=read(ROOT/'catalogue-dev5.json')['public'][item['public']]
        self.assertTrue(case_passed(item,entry,[0,1]))
        for k,v in [('real_elf',True),('measured_native',True),('native_serve',False),
                    ('semantic','other'),('adapter','new'),('consumer','anything'),
                    ('primitive','changed'),('row',0),('ranks',item['ranks'][:1])]:
            with self.assertRaises(ValueError):
                case_passed(dict(item,**{k:v}),entry,[0,1])
        for k in ('passed','audit','recovered'):
            self.assertFalse(case_passed(dict(item,**{k:False}),entry,[0,1]))
        r=copy.deepcopy(item)
        r['ranks'][1]['waves'][-1]['consumed']=0
        self.assertFalse(case_passed(r,entry,[0,1]))


if __name__=='__main__':
    unittest.main()
