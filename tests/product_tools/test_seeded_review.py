from types import SimpleNamespace as N
from unittest import TestCase
from unittest.mock import Mock

from tools.service_validation.sampling_plain import exercise, WAVES, REPEATS
from tools.service_validation.seeded_review import validate_row


class PlainProtocol(TestCase):
    def test_exact_replay(self):
        trial=N(PLAIN=True,RANDOM_TRIAL=True,infer=Mock(),SAMPLE={'prompt':list(range(8))})
        exercise(trial,lambda no_plugin: no_plugin)
        calls=trial.infer.call_args_list
        self.assertEqual(len(calls),REPEATS*len(WAVES))
        for i,(label,n) in enumerate(WAVES):
            self.assertEqual(calls[i].args,('seeded-00-'+label,list(range(n))))
            self.assertEqual(calls[i].kwargs['sampling'],i!=0)
        trial.PLAIN=False
        with self.assertRaisesRegex(ValueError,'CONTROL_SERVICE'):
            exercise(trial,lambda n:True)

    def test_reject_unmatched_protocol(self):
        doc=dict(cached=0,prompts=['x'],tokens=[[1]*4],text=['a'],
                 sampling=dict(temperature=0.8,seed=42,ignore_eos=True))
        raw=dict(usage=dict(prompt_tokens_details=dict(cached_tokens=0),prompt_tokens=2,
                            completion_tokens=4),
                 choices=[dict(index=0,token_ids=[1]*4,text='a',finish_reason='length',
                               prompt_token_ids=[8,9],logprobs=dict(token_logprobs=[-0.1]*4))])
        validate_row(doc,raw,count=1,greedy=False)
        for change in (dict(cached=1),dict(tokens=[[2]*4]),dict(sampling=dict(doc['sampling'],seed=0))):
            with self.assertRaisesRegex(ValueError,'SEEDED_BODY'):
                validate_row(dict(doc,**change),raw,count=1,greedy=False)
        raw['choices'][0]['logprobs']['token_logprobs'][2]=-9999
        with self.assertRaisesRegex(ValueError,'SEEDED_SCORE'):
            validate_row(doc,raw,count=1,greedy=False)
