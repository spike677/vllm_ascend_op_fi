import copy,unittest
from batch_service import actual_deployment,validate_single


class BatchService(unittest.TestCase):
    def test_rank_local_devices_differ_but_stack_identity_cannot(self):
        rows=[dict(rank=i,deployment=dict(tp=2,hardware_logical_device=i,config_sha256='a'*64)) for i in (0,1)]
        self.assertEqual(actual_deployment(rows)['tp'],2)
        for bad in ([rows[0],rows[0]],[rows[0],dict(rank=1,deployment=dict(rows[1]['deployment'],config_sha256='b'*64))],
                    [rows[0],dict(rank=1,deployment=dict(rows[1]['deployment'],hardware_logical_device=None))]):
            with self.assertRaises(ValueError):actual_deployment(bad)

    def test_single_request_requires_both_ranks_zero_hits_and_clean_audit(self):
        good=dict(normal=dict(choices=[1]),fault=dict(choices=[1]),status=dict(requests=[dict(ranks=[
            dict(rank=i,status='NOT_INJECTED',coverage=dict(applied=0),reasons=['DECODE_BATCH_SIZE_ONE']) for i in (0,1)])]),
            audit=[dict(rank=i,leases=0,owners=0,bindings=0,wrappers=0) for i in (0,1)])
        self.assertTrue(validate_single(good))
        changes=[lambda r:r['status']['requests'].clear(),lambda r:r['status']['requests'][0]['ranks'].pop(),
                 lambda r:r['status']['requests'][0]['ranks'][0]['coverage'].update(applied=1),
                 lambda r:r['audit'][0].update(leases=1),lambda r:r['audit'].pop(),
                 lambda r:r['fault'].update(choices=[2])]
        for edit in changes:
            r=copy.deepcopy(good);edit(r)
            with self.assertRaises(ValueError):validate_single(r)
