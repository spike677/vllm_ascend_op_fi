import unittest
from types import SimpleNamespace as NS
from fault_injection.b3.sampling import validate


class V2SamplingBoundary(unittest.TestCase):
    def test_internal_noise_is_not_replaced_by_logit_or_seed_proxy(self):
        sampler=type('Sampler', (), {'__module__':'vllm.v1.worker.gpu.sample.sampler'})()
        runtime=NS(runner=NS(sampler=sampler))
        before=dict(vars(sampler))
        with self.assertRaisesRegex(ValueError, 'V2_SAMPLER_NO_PYTHON_NOISE_OPERAND'):
            validate(runtime)
        self.assertEqual(vars(sampler),before)


if __name__=='__main__':unittest.main()
