import unittest
from independent_weekend_matrix import matrix

class TestMatrix(unittest.TestCase):
    def test_exclusions(self):
        rows=[dict(internal_name=str(i),prediction='EXPECTED_'+p,outcome=o,cause=c) for i,(p,o,c) in enumerate([
            ('CLOSED','REFUSED_BEFORE_ARM',None),('OPEN','UNRESOLVED',None),('OPEN','PASSED',None),
            ('OPEN','FAILED','adapter_defect'),('OPEN','REFUSED_BEFORE_ARM','component_specification')])]
        m=matrix(rows)
        self.assertEqual((m['correct'],m['denominator'],m['excluded_shared_refusals']),(1,3,1))
        self.assertEqual(m['causes'],dict(knowledge=1,implementation=1))
        self.assertIsNone(matrix(rows[:1])['agreement'])
        with self.assertRaises(AssertionError):matrix(rows*2)
if __name__=='__main__':unittest.main()
