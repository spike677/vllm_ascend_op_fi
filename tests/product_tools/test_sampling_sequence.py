from unittest import TestCase

from tools.service_validation.sampling_report import single_sequence


class SamplingSequence(TestCase):
    def setUp(self):
        self.doc=dict(prompts=['x'], tokens=[[42,43,44,45]],
                      sampling=dict(temperature=0.8,seed=42,ignore_eos=True))
        self.raw=dict(choices=[dict(prompt_token_ids=[10,11],token_ids=[42,43,44,45],
                                    index=0,finish_reason='length')],
                      usage=dict(prompt_tokens=2,completion_tokens=4))
        self.waves=[dict(requests=1, membership='a'*64,hits=4,failed=0,consumed=4,attempts=4,
                         histogram={'1-single':4},sampling=dict(verified=True,eligible=4,
                         valid=4,changed=4,greedy=0,discarded=0)) for _ in range(2)]

    def check_interval(self):
        return single_sequence(self.doc,self.raw,self.waves,categorical=True)

    def test_one_sequence_no_need_for_same_output(self):
        x=self.check_interval()
        self.assertEqual(x['derived_prediction_positions'],[1,2,3,4])
        self.assertFalse(x['direct_rng_key_trace'])

    def test_unrelated_sequences(self):
        self.doc.update(prompts=['x','y'],tokens=[[42],[43]])
        with self.assertRaisesRegex(ValueError,'SINGLE_CHOICE'):
            self.check_interval()

    def test_different_delivered_id(self):
        self.raw['choices'][0]['token_ids'][2]=12
        with self.assertRaisesRegex(ValueError,'SINGLE_CHOICE'):
            self.check_interval()

    def test_single_snapshot_or_incomplete_sequence(self):
        self.waves[1]['sampling']['changed']=1
        with self.assertRaisesRegex(ValueError,'SEQUENCE_CDF'):
            self.check_interval()
