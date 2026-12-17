"""Own the bounded private service. A separate process executes the validation plan."""
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time
import urllib.request
import urllib.error

import service_probe20 as trial
from service_probe20 import check, status

EVIDENCE=Path('/evidence')
DRIVER=Path(__file__).with_name('service_executor20.py')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def activate(path,doc):
    with path.open('x',encoding='utf8') as stream:
        json.dump(doc,stream,sort_keys=True,ensure_ascii=False)
        stream.flush()
        os.fsync(stream.fileno())


def receipt_id(query):
    identity=query['identity']
    check(identity and len({x['rank'] for x in identity})==len(identity) and
          len({x['boot'] for x in identity})==len(identity) and
          all([x['rank'] for x in identity]==x['tp'] for x in identity),'MEMBERS')
    raw=dict(service=query['service'],workers=identity,arguments=trial.ARGS,
             build=sha(Path('/trial/build.json')),profile=sha(Path('/trial/profile.json')))
    return hashlib.sha256(json.dumps(raw,sort_keys=True).encode()).hexdigest()


def idle(query, expected):
    check(query.get('exit_code')==0 and receipt_id(query)==expected and
          query.get('active_key','absent') is None and query.get('inflight')==0,'IDENTITY_OR_ACTIVE')
    check([x['rank'] for x in query['ranks']]==[x['rank'] for x in query['identity']],'RANK_SET')
    for x in query['ranks']:
        v=x['value']
        check(x['ok'] and v['owner'] is None and v['report'].get('idle') is True
              and v['report']['pins']==0,'ACTIVE_BINDING')


def safe_resume(session, marker):
    idle(status(),session)
    if not marker.exists():
        return 'no_intent'
    doc=json.loads(marker.read_bytes())
    check(doc['deployment']==session,'RESUME_SERVICE')
    check(doc['stage'] in ('idle','restored'),'UNKNOWN_EXECUTOR_OUTCOME')
    if doc['stage']=='restored':
        folder=EVIDENCE/doc['folder']
        for k in ('open','base','close','restored','idle'):
            check(sha(folder/(k+'.json'))==doc['proof'][k],'CLOSE_RECORD')
        check((EVIDENCE/('checkpoint-'+folder.name+'.json')).is_file(),'OFFLINE_REVIEW_REQUIRED')
        close=json.loads((folder/'close.json').read_bytes())
        check(close['recovery_proven'] and all(x['idle_audit'] and x['bytes_verified']
              for x in close['ranks']),'RESUME_AUDIT')
    return doc['stage']


def control_absent(plain):
    if plain:
        check('DCAT_SERVICE_SOCKET' not in os.environ, 'UNEXPECTED_CONTROL_ENV')
        target=Path('/tmp/dcatpfi/control.sock')
    else:
        target=Path(os.environ['DCAT_SERVICE_SOCKET'])
    return not os.path.lexists(target)


def launch():
    # All files installed before the window remain immutable. A tool-only correction
    # can arrive on the read-only trial mount after explicit review of the first error.
    if not trial.PLAIN:
        from dcatpfi_tools.service_control import software
    deadline=time.monotonic()+3150
    launcher=trial.LAUNCH
    process=sp.Popen(launcher)
    cause='window_timeout'
    try:
        started=time.monotonic()
        while time.monotonic()<min(started+1580,deadline):
            check(process.poll() is None,'SERVICE_EXIT')
            try:
                with urllib.request.urlopen(trial.BASE+'/health',timeout=6) as r:
                    if r.status==200:break
            except OSError:
                pass
            time.sleep(2)
        else:
            raise RuntimeError('STARTUP_TIMEOUT')
        try:
            urllib.request.urlopen(trial.request_json('/b3/control',dict(action='status',payload={})),timeout=5)
        except urllib.error.HTTPError as err:
            check(err.code==404,'ADMIN_ROUTE')
            activate(EVIDENCE/'listener.json',dict(business_status=err.code,measure=trial.MEASURE,socket_only=True))
        else:
            raise RuntimeError('EXPOSED_ADMIN_ROUTE')
        trial.infer('warm-up',[list(range(30,94))] if trial.V41 else trial.SAMPLE['prompt'],1 if trial.V41 else 4)
        trial.stream_checks()
        trial.chat_check()
        sequence=Path('/trial/control-sequence.json').is_file()
        if sequence:
            from sequence_control22 import exercise
            exercise(trial,idle,receipt_id,control_absent)
        if trial.PLAIN:
            check(control_absent(True),'UNEXPECTED_SOCKET')
            single=trial.V41 and not trial.MULTI
            trial.infer('baseline',[list(range(30,94))] if single else trial.SAMPLE['prompt'][:3],
                        1 if single else 4)
            if trial.RANGE_CONTROL:
                from range_plain import exercise as range_control
                range_control(trial,control_absent)
            elif trial.SEEDED_CONTROL:
                from sampling_plain import exercise as seeded
                seeded(trial, control_absent)
            elif not trial.V41 and not sequence:
                # Repeat the exact short prompts on an independent extension-free instance.
                # Preserve the startup warmup and first baseline above, even if they differ.
                for step in range(19):
                    for phase in ('base', 'restored'):
                        trial.infer(f'paired-{step:02d}-{phase}', trial.SAMPLE['prompt'][:3], 4)
                    trial.infer(f'array-{step:02d}', trial.SAMPLE['prompt'], 4)
                check(control_absent(True), 'UNEXPECTED_SOCKET')
            if Path('/trial/health_pair65.py').is_file():
                check(trial.V41 and trial.MULTI and control_absent(True),'HEALTH_PLAIN')
                for repeat in range(2):
                    for i,(offset,p) in enumerate(((200,0),(200,1),(330,1))):
                        prompt=list(range(offset,offset+128))*3+trial.SAMPLE['prompt'][p]
                        trial.infer(f'health-long-{repeat}-{i}',[prompt],4)
                    trial.infer(f'health-short-{repeat}',trial.SAMPLE['prompt'][:3],4)
                check(control_absent(True),'UNEXPECTED_SOCKET')
            if trial.LONG_CONTROL:
                prompts=json.loads(Path('/trial/long-control.json').read_bytes())['waves']
                for i,batch in enumerate(prompts):
                    trial.infer(f'long-control-{i}',batch,4)
                check(control_absent(True),'UNEXPECTED_SOCKET')
            protocol=Path('/trial/role-control.json')
            if protocol.is_file():
                # No plugin. Use separate cache namespaces instead of resets at the
                # two boundaries. Verify actual cached tokens in each raw response.
                cfg=json.loads(protocol.read_bytes())
                check(not trial.V41 and not sequence and cfg['pairs']==6,'ROLE_CONTROL')
                waves=cfg['waves']
                for n in range(cfg['pairs']):
                    prefix=f'paired-long-{n:02d}-'
                    trial.infer(prefix+'base',waves[-1],control_salt=prefix+'base' if n else None)
                    for i,batch in enumerate(waves):
                        trial.infer(prefix+f'work-{i}',batch,control_salt=prefix+'work')
                    trial.infer(prefix+'restored',waves[-1],control_salt=prefix+'restored')
                trial.infer('paired-long-warm',waves[-1],control_salt=prefix+'restored')
                check(control_absent(True),'UNEXPECTED_SOCKET')
            activate(EVIDENCE/'completed.json',dict(plain=True,argv=launcher,qualification_granted=False))
            cause='plain'
            return
        if trial.ATTENTION_TRACE:
            from attention_survey import run
            cause='attention_survey'
            run(trial,idle,receipt_id,software()['sha256'])
            cause='completed'
            return
        if trial.SURVEY:
            from projection_survey import run
            cause='survey'
            run(trial,idle,receipt_id,software()['sha256'])
            cause='completed'
            return
        if trial.MULTI:
            # Match the clean, three-prompt plain baseline before an isolated trial.
            from service_trial21 import PERMIT
            check(not PERMIT.exists() and not PERMIT.is_symlink(), 'PREMATURE_GRANT')
            first=status()
            token=receipt_id(first)
            idle(first,token)
            trial.infer('before-grant',trial.SAMPLE['prompt'][:3],4)
            idle(status(),token)
        if trial.SCOPED:
            cause='admission_setup'
            from service_trial21 import authorize
            before=status()
            session=receipt_id(before)
            idle(before,session)
            listing=authorize(trial,session,receipt_id,software()['sha256'])
            cause='executor'
        else:
            listing=trial.command('initial','list fault')
            session=receipt_id(listing)
        check(all(x['software']['sha256']==software()['sha256'] for x in listing['identity']),'BUILD')
        idle(status(),session)
        activate(EVIDENCE/'identity.json',dict(id=session,sites=listing['sites'],entry=launcher))
        marker=EVIDENCE/'last-state.json'
        driver=DRIVER.with_name('service_load20.py') if trial.OPERATION in ('load','admission-load','multi-load','roles-load','roles-long-load') else DRIVER
        # No automatic retry. A corrected executor must be explicitly staged and hashed.
        for index in range(16):
            check(process.poll() is None,'SERVICE_EXIT')
            previous=safe_resume(session,marker)
            folder=EVIDENCE/('attempt-'+str(index))
            folder.mkdir()
            activate(folder/'begin.json',dict(session=session,driver_sha256=sha(driver),prior=previous))
            seconds=deadline-time.monotonic()
            check(seconds>0,'WINDOW_EXPIRED')
            rc=sp.run([sys.executable,'-B',str(driver),str(folder)],timeout=seconds).returncode
            if rc==0:
                idle(status(),session)
                cause='completed'
                break
            activate(folder/'first-failure.json',dict(rc=rc,service=session))
            cause='unsafe_to_resume'
            safe_resume(session,marker)
            cause='executor_failed_safe'
            # Up to the original deadline. Each new attempt needs a matching explicit approval.
            note=DRIVER.with_name('resume-'+str(index)+'.json')
            while not note.exists():
                check(time.monotonic()<deadline and process.poll() is None,'WINDOW_EXPIRED')
                time.sleep(2)
            decision=json.loads(note.read_bytes())
            check(decision['session']==session and decision['previous_sha256']==sha(driver),'WRONG_SESSION')
            if decision['action']=='stop':
                raise RuntimeError('OPERATOR_CLOSED')
            check(decision['action']=='resume','UNKNOWN_DECISION')
            driver=DRIVER.with_name('executor-'+str(index+1)+'.py')
            check(not driver.is_symlink() and sha(driver)==decision['corrected_sha256'],'EXECUTOR_DRIFT')
        check(cause=='completed','ATTEMPT_LIMIT')
    except BaseException as error:
        cause += ':'+type(error).__name__+':'+str(error)[:120]
        raise
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(100)
        activate(EVIDENCE/'release.json',dict(reason=cause,exit=process.returncode,elapsed=time.monotonic()-started,
                 removed=control_absent(trial.PLAIN)))


if __name__=='__main__':
    launch()
