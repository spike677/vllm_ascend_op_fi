import types,unittest
from rc1_negatives import payloads
from fault_injection.b3.control_contract import validate

class NegativePayloadTests(unittest.TestCase):
    def test_every_identity_negative_refuses_on_each_rank_before_execution(self):
        boot=dict(ranks=[dict(rank=r,value=dict(boot_id='boot'+str(r),recipes={'b3.row18.norm_output':dict(recipe_sha256='a'*64)})) for r in (0,1)])
        for label,payload in payloads(boot,[0,1]):
            for rank in (0,1):
                runtime=types.SimpleNamespace(mode='acceptance',group=types.SimpleNamespace(members=[0,1]),rank=rank,boot_id='boot'+str(rank))
                if label=='extra_recipe_parameter':
                    validate(runtime,payload['contract'],digest='a'*64)
                    self.assertNotEqual(set(payload),{'name','owner','generation','contract'})
                else:
                    with self.assertRaises(ValueError):validate(runtime,payload['contract'],digest='a'*64)

if __name__=='__main__':unittest.main()
