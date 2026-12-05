import hashlib
import tempfile
import unittest
from pathlib import Path
from profile_preflight import check


class ProfileTests(unittest.TestCase):
    def test_sampling_cannot_silently_use_greedy(self):
        for temperature in (0,-1,True):
            with self.assertRaisesRegex(ValueError,'RANDOM_SAMPLING'):
                check(dict(name='b3.row24.sampling_noise_bias',temperature=temperature),'text')
        self.assertEqual(check(dict(name='b3.row24.sampling_noise_bias',temperature=1),'text')['status'],'REQUEST_CONFIGURATION_PASSED')

    def test_batch_and_threshold_require_actual_trigger(self):
        with self.assertRaisesRegex(ValueError,'EIGHT_CONCURRENT'):
            check(dict(name='b3.row10.batch_scale_crowding'),'b8')
        self.assertTrue(check(dict(name='b3.row10.batch_scale_crowding'),'b8',concurrent_requests=8)['real_scheduler_join_required'])
        for count in (4096,None):
            with self.assertRaisesRegex(ValueError,'THRESHOLD'):
                check(dict(name='b3.row6.position_clip'),'8k',token_count=count)
        self.assertFalse(check(dict(name='b3.row6.position_clip'),'8k',token_count=4097)['npu_verified'])

    def test_visual_fixture_and_context_are_exact(self):
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)/'fixture.png';p.write_bytes(b'fixture')
            item=dict(name='b3.row17.visual_compute_precision')
            with self.assertRaisesRegex(ValueError,'FIXTURE_SHA'):
                check(item,'vision',image=p,image_sha256='0'*64)
            check(item,'vision',image=p,image_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        with self.assertRaisesRegex(ValueError,'CONTEXT_BOUNDS'):
            check(dict(name='b3.row18.norm_output',max_tokens=8),'text',token_count=8190)


if __name__=='__main__':unittest.main()
