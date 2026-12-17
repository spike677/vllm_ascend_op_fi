"""Installed dcat representatives. Inspect each workload increment, including true HTTP concurrency."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time

import service_probe20 as trial
from service_executor20 import step
from service_probe20 import check, command, infer, save, status, SAMPLE, B8
from service_recovery20 import check_clean, check_output
from service_window_controller import EVIDENCE, idle, receipt_id, sha, activate

REPRESENTATIVES=(B8,'quant.scale_overestimate','weight.scale_corruption')
if trial.OPERATION in ('roles-load','roles-long-load'):
    PUBLIC=trial.installed_public()
    from service_trial21 import load_targets
    ROLE_STRESS=load_targets(json.loads(Path('/trial/build.json').read_bytes())['sha256'],'v41' if trial.V41 else 'q4')
    names={v['internal_name']:k for k,v in PUBLIC.items()}
    REPRESENTATIVES=tuple(names[t] for t in ROLE_STRESS)
    check(len(set(REPRESENTATIVES))==len(ROLE_STRESS),'LOAD_ROLES')
P=SAMPLE['prompt']
A='The archive contains a blue notebook and a red pencil. '*148
B='The archive contains a white notebook and a black pencil. '*148
if trial.V41:
    # Token IDs only, within the reviewed short-context fixture. No tokenizer.
    A=list(range(200,328))*3
    B=list(range(330,458))*3
    if trial.OPERATION=='roles-long-load':
        # 4098 tokens on the first request. Parallel trials keep their original mix.
        A=(A*11)[:4098-len(P[0])]
        B=(B*11)[:4098-len(P[1])]


# The 8-way HTTP timing probe uses one 384-token prefix on each odd request,
# independent of the 4098-token boundary probed by the other request groups.
PARALLEL_A=A[:384] if trial.V41 else A


def prompts():
    return [[A+P[0]], [A+P[1]], [B+P[1]]]


def load_switch(label, action, name, deployment, key):
    # This request belongs entirely to the old state. Only the CLI switches state.
    with ThreadPoolExecutor(1) as pool:
        active=pool.submit(infer,label+'-request',P[:1],128,sampling=trial.RANDOM_TRIAL)
        seen=False
        while not active.done():
            current=status()
            check(receipt_id(current)==deployment and current['active_key']==key,'SWITCH_IDENTITY')
            if current['inflight']:
                save(label+'-inflight',current)
                seen=True
                break
            time.sleep(.02)
        if not seen and action=='inject':
            active.result()
            raise ValueError('INJECT_LOAD_NOT_OBSERVED')
        reply=command(label,action+' '+name)
        active.result()
    return reply


def micro_cases():
    yield P[:1],128
    for batch in (*prompts(),P[:2],P,[A+P[3],P[5]]):
        yield batch,4
    for i,p in enumerate(P):
        yield [p if i%2==0 else PARALLEL_A+p],8


def parallel(size):
    with ThreadPoolExecutor(size) as pool:
        futures=[pool.submit(infer,f'parallel-{size}-{i}',[P[i] if i%2==0 else PARALLEL_A+P[i]],8,
                             sampling=trial.RANDOM_TRIAL and (size<8 or i%2==0))
                 for i in range(size)]
        return [job.result() for job in futures]


def sequence(prefix):
    return [infer(prefix+str(i),batch,sampling=trial.RANDOM_TRIAL) for i,batch in enumerate(prompts())]


def run(name,session):
    PUBLIC=trial.installed_public()
    internal=PUBLIC[name]['internal_name']
    meta=dict(public=name,deployment=session,folder=trial.OUT.relative_to(EVIDENCE).as_posix())
    step('idle',meta)
    show=command('show','show '+name)
    check(show['sites'][internal].get('site') and all(x['value']['supported'] for x in show['ranks']),'SITE')
    base=sequence('base-')
    idle(status(),session)
    step('opening',meta)
    opened=load_switch('open','inject',name,session,None)
    key=opened['active_key']
    step('active',dict(meta,key=key))
    try:
        live=status()
        check(key['name']==internal and receipt_id(live)==session and live['active_key']==key,'OPEN_IDENTITY')
        command('duplicate','inject '+name,4)
        sequence('active-')
        command('one','query '+name)
        infer('array-2',P[:2],sampling=trial.RANDOM_TRIAL)
        command('pair','query '+name)
        infer('array-8',P,sampling=trial.RANDOM_TRIAL)
        command('eight','query '+name)
        for size in (1,2,8):
            parallel(size)
            command('batch-'+str(size),'query '+name)
        # A real multi-request workload must continue after all prior requests exit.
        infer('mixed',[A+P[3],P[5]],sampling=trial.RANDOM_TRIAL)
        command('last','query '+name)
        if trial.RANDOM_TRIAL:
            infer('greedy-only',P[:2])
            command('greedy-check','query '+name)
    finally:
        state=status()
        check(receipt_id(state)==session and not state['inflight'] and state['active_key']==key and
              all(r['value']['owner']==key['owner'] for r in state['ranks']),'CLOSE_OWNER')
        step('closing',dict(meta,key=key))
        closed=load_switch('close','clean',name,session,key)
    restored=sequence('restored-')
    end=command('idle','query')
    idle(end,session)
    vocabulary=name=='lm_head.vocabulary_collapse'
    check_clean(closed,end,vocabulary or name=='weight.scale_corruption',vocabulary=vocabulary)
    image=json.loads((EVIDENCE/'begin.json').read_bytes())['image']
    for a,b in zip(base,restored):
        check_output(a,b,end['identity'],image,development=True)
    save('result',dict(stage='collected',status='pending_independent_review',qualification_granted=False))
    step('idle',meta)


def main():
    identity=json.loads((EVIDENCE/'identity.json').read_bytes())
    deployment=identity['id']
    initial=status()
    idle(initial,deployment)
    micro=trial.MULTI
    check(micro==trial.V41 and all(x['async_scheduling'] is (not micro) and x['capacity']==8
              and x['prefix'] is (not micro) and not x['measure'] and x['plugin'] and
              x['profile']==('v41-tp2-ep2' if micro else 'q4-tp2') for x in initial['identity']),'CONFIG')
    parent=Path(sys.argv[1])
    for i,public in enumerate(REPRESENTATIVES):
        folder=parent/('load-'+str(i))
        folder.mkdir()
        trial.OUT=folder
        run(public,deployment)
        hashes={p.relative_to(EVIDENCE).as_posix():sha(p) for p in sorted(folder.iterdir()) if p.is_file()}
        activate(EVIDENCE/('load-'+str(i)+'.json'),dict(deployment=deployment,public=public,files=hashes))
    idle(status(),deployment)
    if trial.OPERATION in ('admission-load','multi-load','roles-load','roles-long-load'):
        from service_trial21 import revoke
        PUBLIC=trial.installed_public()
        trial.OUT=parent
        permit,={identity['sites'][PUBLIC[p]['internal_name']]['permit'] for p in REPRESENTATIVES}
        revoke(permit)
        after=command('after-revoke','list fault')
        check(receipt_id(after)==deployment and all('reason' in s and 'permit' not in s
              for s in after['sites'].values()),'DEFAULT_READ_ONLY')
    activate(EVIDENCE/'completed.json',dict(stress=True,real_elf=False,qualification_granted=False))


if __name__=='__main__':
    main()
