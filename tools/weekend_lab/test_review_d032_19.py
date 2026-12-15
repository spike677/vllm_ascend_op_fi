"""Cross-check the per-request audit against synthetic, known operations."""
import copy
import unittest
from types import SimpleNamespace as Obj

from test_squeeze_v2_19 import Runner
from fault_injection.b3.quant_squeeze import Squeeze
from fault_injection.b3.quant_squeeze_v2 import SqueezeV2
from review_d032_19 import check_example,verify


def sample(mode):
    r=Runner()
    scale=64 if mode in ('outlier','transfer_only','requant_scale') else 1
    h=SqueezeV2(r,r.proj,r.ops,Squeeze(mode,scale),measure=True)
    h.attach()
    for i in (1,2,8,8):
        r.execute_model(Obj(num_scheduled_tokens={str(k):k+2 for k in range(i)}))
    h.detach()
    return h.report()


class Audit(unittest.TestCase):
    def test_control_and_five_variants(self):
        for mode in ('control','shared_int8','shared_7','transfer_only','requant_scale','outlier'):
            with self.subTest(mode=mode):
                report=sample(mode)
                verify(report)
                for k in ('1-multi','2-multi','8-multi'):
                    obs=check_example(report,k)
                    if mode=='transfer_only':
                        self.assertEqual(obs['changed_codes'],0)
                        self.assertEqual(obs['new_collisions'],0)
                    if mode.startswith('shared_') and k=='1-multi':
                        self.assertEqual(obs['changed_requests'],0)

    def test_tamper(self):
        base=sample('shared_int8')
        for change in (dict(idle=False),dict(steps=5),dict(missing=True),dict(first_failure='LOST')):
            with self.assertRaises(ValueError):verify(dict(base,**change))
        for field in ('start','q_used','scale_used','normal_elements'):
            report=copy.deepcopy(base)
            rows=report['examples']['8-multi']['detail']['metrics']['per_request']
            if field=='start':rows[0][field]=1
            elif field=='q_used':rows[0][field]=rows[0]['q_before']
            elif field=='scale_used':rows[1][field]['min']=1e5
            else:rows[0][field]=0
            with self.assertRaises(ValueError):check_example(report,'8-multi')


if __name__=='__main__':unittest.main()
