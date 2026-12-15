"""Replay the observed array sizes and wall-clock spacing with no grant and no writes."""
import hashlib
import json
from pathlib import Path
import time

ARCHIVE='7111334c220567287b8bf1af6f54df2d79c3af1b0c59e5022f2339e07a30c540'
WIDTHS=(3,1,1,2,3,3)
PHASES=('base','work-0','work-1','work-2','work-3','restored')


def require(ok,code):
    if not ok:
        raise ValueError(code)


def recipe(get, keys):
    folders=sorted([k[7:-9] for k in keys if k.startswith('device/attempt-') and k.endswith('/base.json')],
                   key=lambda k:get(k+'base')['started'])
    warm=get('warm-up')['prompts']
    samples=[]
    for folder in folders:
        for phase,width in zip(PHASES,WIDTHS,strict=True):
            sample=get(folder+phase)
            require(sample['prompts']==warm[:width] and all(len(t)==4 for t in sample['tokens']),
                    'PROMPT_ORDER')
            samples.append(sample)
    origin=samples[0]['started']
    return dict(source=ARCHIVE,widths=list(WIDTHS),starts=[round(s['started']-origin,5) for s in samples],
                prompts=warm)


def verify(series,prompts):
    require(series['source']==ARCHIVE and series['widths']==list(WIDTHS)
            and series['prompts']==prompts and len(prompts)==8,'CONTROL_INPUTS')
    starts=series['starts']
    require(len(starts)==19*len(WIDTHS) and starts[0]==0 and starts[-1]<300 and
            all(0<b-a<10 for a,b in zip(starts,starts[1:])),'CONTROL_TIMELINE')


def create(path):
    from service_review20 import read_archive
    raw,_,info=read_archive(Path('.codex-tmp/dcat-blue-1215-service-qad2'))
    require(info['archive']==ARCHIVE,'ARCHIVE')
    series=recipe(lambda label:json.loads(raw['device/'+label+'.json']),raw)
    verify(series,json.loads((path/'prompts.json').read_bytes())['prompt'])
    (path/'control-sequence.json').write_text(json.dumps(series,sort_keys=True),encoding='utf8')


def exercise(trial,idle,receipt_id,control_absent):
    from service_trial21 import PERMIT
    path=Path('/trial/control-sequence.json')
    series=json.loads(path.read_bytes())
    verify(series,trial.SAMPLE['prompt'])
    identity=None
    for phase in ('before','after'):
        require(not PERMIT.exists() and not PERMIT.is_symlink(),'UNEXPECTED_PERMIT')
        if trial.PLAIN:
            require(control_absent(True),'UNEXPECTED_CONTROL')
        else:
            status=trial.status()
            identity=identity or receipt_id(status)
            idle(status,identity)
            trial.save('sequence-'+phase,status)
        if phase=='after':
            break
        start=time.monotonic()
        for pos,at in enumerate(series['starts']):
            # Pacing only. Never use time as proof that a request or a reader is idle.
            time.sleep(max(0,start+at-time.monotonic()))
            step,index=divmod(pos,len(WIDTHS))
            trial.infer(f'sequence-{step:02d}-{index}',series['prompts'][:WIDTHS[index]],4)
    trial.save('sequence-end',dict(no_grant=True,plain=trial.PLAIN,identity=identity,
                                  sequence_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
