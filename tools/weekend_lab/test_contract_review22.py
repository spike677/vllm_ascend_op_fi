from unittest import TestCase

from contract_review22 import PREVIOUS, ROOT, difference, same_behavior, read
from gates_admission21 import artifact_info, CONTRACT_WHEEL, installation


class Artifact(TestCase):
    def test_installed(self):
        names,_=installation(CONTRACT_WHEEL)
        self.assertEqual(len(names),9)
        self.assertEqual(difference(),read(ROOT/'dev7-difference.json'))
        with self.assertRaisesRegex(ValueError,'UNREVIEWED_INSTALL'):
            artifact_info('0'*64)

    def test_mismatched_behavior(self):
        before=read(ROOT/'catalogue-dev5.json')['public']
        after=read(ROOT/'catalogue-dev7.json')['public']
        for name in (PREVIOUS,'quant.scale_transfer_corruption'):
            old,new=before[name]['semantic'],after[name]['semantic']
            same_behavior(name,old,new)
            for key,v in [('restore','changed'),('gain',.7),('consumer','other'),
                          ('semantic_version','older'),('invariant','other')]:
                with self.subTest(public=name,field=key),self.assertRaisesRegex(ValueError,'CONTRACT_CHANGE'):
                    same_behavior(name,old,dict(new,**{key:v}))
