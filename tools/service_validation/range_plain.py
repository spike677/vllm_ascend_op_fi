"""Qwen4 short-request control. No installation, management or injection."""
import json
from pathlib import Path
import time

SOURCE = 'eb6a1b89783d79f2c5536a1b44a7ed512aca241d21928b0bed7cca5ec3258c5a'
WIDTHS = (3,1,1,2,3,3)
PHASES = ('base','work-0','work-1','work-2','work-3','restored')
PAIRS = 19


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def create(dest):
    if __package__:
        from .replay.receipts import read_archive
    else:
        from replay.receipts import read_archive
    data,_,info = read_archive(Path('.codex-tmp/dcat-blue-1215-service-qx35'))
    check(info['archive']==SOURCE and info['device']['result']=='FINISHED','RANGE_SOURCE')
    prompts = json.loads((dest/'prompts.json').read_bytes())['prompt'][:3]
    before = []
    for field,n in zip(PHASES,WIDTHS):
        row = json.loads(data['device/attempt-0/full_k_cancellation-dcat/'+field+'.json'])
        check(row['prompts']==prompts[:n] and row['cached']==0
              and all(len(t)==4 for t in row['tokens']),'RANGE_SOURCE_INPUT')
        before.append(row['started'])
    times = [round(s-before[0],5) for s in before]
    (dest/'range-requests.json').write_bytes(json.dumps(dict(
        source=SOURCE,starts=times,prompts=prompts),sort_keys=True).encode())


def protocol(trial):
    if __package__:
        from .service_trial21 import RANGE_WHEEL
    else:
        from service_trial21 import RANGE_WHEEL
    cfg = json.loads(Path('/trial/range-requests.json').read_bytes())
    times = cfg['starts']
    check(trial.PLAIN and not trial.V41 and not trial.MEASURE and not trial.SEEDED_CONTROL
          and json.loads(Path('/trial/build.json').read_bytes())['sha256']==RANGE_WHEEL
          and cfg['source']==SOURCE and cfg['prompts']==trial.SAMPLE['prompt'][:3]
          and len(times)==len(WIDTHS) and times[0]==0 and times[-1]<15
          and all(0<b-a<5 for a,b in zip(times,times[1:])),'RANGE_PLAIN_SCOPE')
    return cfg


def validate(trial,request,parsed):
    cfg = protocol(trial)
    check(parsed.enable_prefix_caching and parsed.async_scheduling and parsed.max_num_seqs==8,
          'RANGE_PLAIN_SERVICE')
    for n in set(WIDTHS):
        batch = cfg['prompts'][:n]
        raw = trial.trial_request(batch,4,False)
        check(raw==dict(model='acceptance',prompt=batch,temperature=0,seed=42,max_tokens=4,
                        return_token_ids=True,ignore_eos=True),'RANGE_PLAIN_PROTOCOL')
        req = request.model_validate(raw)
        check(req.prompt==batch and req.logprobs is None and req.seed==42 and req.temperature==0,
              'RANGE_PLAIN_BODY')


def exercise(trial,absent):
    cfg = protocol(trial)
    for pair in range(PAIRS):
        check(absent(True),'RANGE_CONTROL_PRESENT')
        start = time.monotonic()
        for step, (offset,n) in enumerate(zip(cfg['starts'],WIDTHS)):
            time.sleep(max(0,start+offset-time.monotonic()))
            doc = trial.infer(f'pair-{pair:02d}-{step}',cfg['prompts'][:n],4)
            check(doc['cached']==0,'RANGE_PLAIN_PREFIX')
    check(absent(True),'RANGE_CONTROL_PRESENT')
