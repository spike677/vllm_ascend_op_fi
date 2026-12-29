"""No-extension Qwen4 controls. Match RPC contents and order only, not timing."""
from pathlib import Path
import json

# The deployment and inputs are checked by the enclosing plain window.
WAVES = (('greedy-control',3),('random-control-0',3),('random-control-1',3),
         ('base',3),('work-0',1),('work-1',1),('work-2',2),('work-3',3),('restored',3))
REPEATS=19


def check(condition, label):
    if not condition:
        raise ValueError(label)


def validate(driver, request_type):
    if __package__:
        from .service_trial21 import SAMPLING_WHEEL
    else:
        from service_trial21 import SAMPLING_WHEEL
    check(driver.PLAIN and not driver.V41 and not driver.ROLES and not driver.MEASURE
          and driver.RANDOM_TRIAL and driver.OPERATION=='plain'
          and json.loads(Path('/trial/build.json').read_bytes())['sha256']==SAMPLING_WHEEL
          and not any(Path('/trial',name).exists() for name in ('control-sequence.json',
                  'role-control.json','long-control.json','index-protocol.json')), 'RANDOM_CONTROL_SCOPE')
    prompts=driver.SAMPLE['prompt']
    check(len(prompts)==8 and all(type(p) is str and p for p in prompts), 'RANDOM_CONTROL_PROMPTS')
    for label,n in WAVES:
        raw=driver.trial_request(prompts[:n],4,label!='greedy-control')
        record=request_type.model_validate(raw)
        check(record.prompt==prompts[:n] and record.seed==42 and record.max_tokens==4
              and record.temperature==(0 if label=='greedy-control' else 0.8)
              and record.ignore_eos and record.return_token_ids and record.logprobs==5
              and 'cache_salt' not in raw,'RANDOM_CONTROL_REQUEST')


def exercise(driver, absent):
    check(driver.PLAIN and driver.RANDOM_TRIAL and absent(True),'RANDOM_CONTROL_SERVICE')
    for i in range(REPEATS):
        for label,n in WAVES:
            driver.infer(f'seeded-{i:02d}-{label}', driver.SAMPLE['prompt'][:n],
                         sampling=label!='greedy-control')
        check(absent(True),'RANDOM_CONTROL_SOCKET')
