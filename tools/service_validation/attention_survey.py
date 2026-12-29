"""Unarmed attention observations on a single cold request at a time."""

import hashlib
import json
from pathlib import Path


def cases(v41):
    # Identical logical prefix in every shape. Cache salts isolate Q4 samples.
    if __package__:
        from .service_trial21 import text_waves
    else:
        from service_trial21 import text_waves
    prefix = text_waves()[0][0]
    for i, length in enumerate((91, 512, 514, 4096) * 2):
        yield [prefix[:length]], None if v41 else 'attention-shape-%02d' % i


def run(trial, idle, receipt_id, installed):
    if __package__:
        from .service_trial21 import PERMIT, ATTENTION_BUILDS, ATTENTION_RUNS
    else:
        from service_trial21 import PERMIT, ATTENTION_BUILDS, ATTENTION_RUNS
    check = trial.check
    build = json.loads(Path('/trial/build.json').read_bytes())
    artifact = Path('/trial') / build['wheel']
    check(hashlib.sha256(artifact.read_bytes()).hexdigest() == build['sha256'] in ATTENTION_BUILDS
          and trial.MEASURE and trial.ATTENTION_TRACE and not trial.SURVEY and not trial.INDEX_TRACE
          and trial.OPERATION == ATTENTION_RUNS['v41' if trial.V41 else 'q4'], 'ATTENTION_INSTALL')
    original = trial.status()
    session = receipt_id(original)
    workers = original['identity']
    check([w['rank'] for w in workers] == [0, 1] and
          all(w['survey_only'] and w['measure'] and w['software']['sha256'] == installed
              and 'fault_injection/b3/service_attention_survey.py' in w['software']['loaded']
              for w in workers), 'ATTENTION_BINDING')

    def snapshot(label, state):
        idle(state, session)
        check(not PERMIT.exists() and not PERMIT.is_symlink(), 'ATTENTION_TRIAL')
        trial.save(label, state)
        counts = {}
        for rank in state['ranks']:
            v = rank['value']
            t = v['trace']
            check(t['read_only'] and not t['failed'] and not t['pending'] and not t['dropped']
                  and v['owner'] is None and len(t['sites']) == (2 if trial.V41 else 1),
                  'ATTENTION_AUDIT')
            counts[rank['rank']] = t['calls']
        return counts

    before = snapshot('survey-before', original)
    check(before == {0: 0, 1: 0}, 'ATTENTION_PREEXISTING')
    for i, (batch, salt) in enumerate(cases(trial.V41)):
        trial.infer('survey-%d' % i, batch, 3, control_salt=salt)
        after = snapshot('survey-after-%d' % i, trial.status())
        check(before.keys() == after.keys() and all(after[r] > before[r] for r in before),
              'ATTENTION_NO_CALL')
        before = after
    trial.save('identity', dict(id=session, entry=trial.LAUNCH, sites={}, read_only=True))
    trial.save('completed', dict(attention_survey=True, qualification_granted=False, injections=0))
