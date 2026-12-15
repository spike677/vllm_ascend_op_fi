from copy import deepcopy
import unittest
from pack_service21 import archive, release_scope, GATES, WHEEL


class Offline(unittest.TestCase):
    def test_no_second_implementation(self):
        self.assertEqual(archive({'a':b'1','b':b'2'}),archive({'b':b'2','a':b'1'}))
        for f in ('../a','/root','C:/escape','a/b.PY','x/worker.py','extras/module.pyd','SHA256SUMS'):
            with self.assertRaises(ValueError):
                archive({f:b'not allowed'})

    def test_seven_distinct_proofs_and_every_route(self):
        item=dict(model='q4',build=WHEEL,complete=True,site_elf=False,qualification_granted=False,
                  a3_hardware=False,rows=dict(cfe=8,dcat=8),variants=dict(cfe=9,dcat=9,reopen=1),
                  routes=[19,19],recovered=9,gates=[dict(name=x,complete=True,index=i)
                    for i,x in enumerate(GATES,1)])
        release_scope(item,'q4')
        for i in range(7):
            bad=deepcopy(item)
            bad['gates'][i]['complete']=False
            with self.assertRaises(ValueError):
                release_scope(bad,'q4')
        for changes in ({'model':'v41'},{'site_elf':True},{'routes':[18,19]},
                        {'recovered':8},{'qualification_granted':True},{'build':'wrong'}):
            with self.assertRaises(ValueError):
                release_scope(dict(item,**changes),'q4')


if __name__=='__main__':
    unittest.main()
