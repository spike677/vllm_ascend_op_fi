"""Bounded projection observation. No admission or write operation."""


def run(trial, idle, receipt_id, installed):
    if __package__:
        from .service_trial21 import PERMIT, SURVEY_BUILDS
    else:
        from service_trial21 import PERMIT, SURVEY_BUILDS
    check = trial.check
    import hashlib
    import json
    from pathlib import Path
    build=json.loads(Path('/trial/build.json').read_bytes())
    artifact=Path('/trial')/build['wheel']
    check(hashlib.sha256(artifact.read_bytes()).hexdigest()==build['sha256'] in SURVEY_BUILDS and trial.MEASURE and trial.OPERATION == 'roles-measure',
          'SURVEY_INSTALL')
    original = trial.status()
    session = receipt_id(original)
    workers = original['identity']
    check(all(w.get('survey_only') and w['measure'] and w['software']['sha256']==installed and
              'fault_injection/b3/service_projection_survey.py' in w['software']['loaded']
              for w in workers), 'SURVEY_BINDING')

    def snapshot(label, state):
        idle(state, session)
        check(not PERMIT.exists() and not PERMIT.is_symlink(), 'SURVEY_TRIAL')
        trial.save(label, state)
        calls=[]
        for rank in state['ranks']:
            v=rank['value']
            t=v['trace']
            check(t['read_only'] and not t['failed'] and not t['pending']
                  and not t['dropped'] and not v['owner'], 'SURVEY_AUDIT')
            calls.append(t['calls'])
        return calls

    before=snapshot('survey-before',original)
    for i,width in enumerate((1, 3, 8, 1)):
        trial.infer('survey-%d'%i, trial.SAMPLE['prompt'][:width], 4)
        after=snapshot('survey-after-%d'%i,trial.status())
        check(len(before)==len(after) and all(a>b for a,b in zip(after,before)), 'SURVEY_NO_CALL')
        before=after
    trial.save('identity',dict(id=session,entry=trial.LAUNCH,sites={},read_only=True))
    trial.save('completed',dict(survey=True, qualification_granted=False, injections=0))
