"""Run host-side legacy commands; never execute the frontend through docker exec."""
import argparse,hashlib,json,os,socket,subprocess,time,traceback
from http.client import HTTPConnection
from pathlib import Path
DCAT='/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat'
VENV='/opt/dcatpfi/venv312'


def http(path,method,url,payload=None):
    class Connection(HTTPConnection):
        def connect(self):
            self.sock=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);self.sock.settimeout(300);self.sock.connect(str(path))
    connection=Connection('localhost',timeout=300)
    try:
        connection.request(method,url,body=json.dumps(payload).encode() if payload is not None else None,headers={'Content-Type':'application/json'})
        reply=connection.getresponse();raw=reply.read();value=json.loads(raw)
        if reply.status!=200:raise ValueError('DEMO_HTTP_FAILED:'+str(reply.status)+':'+raw.decode())
        return value
    finally:connection.close()


def run(root,sockets,source,process):
    root,source,sockets=map(Path,(root,source,sockets));results=[]
    for scenario in ('normal','unverified'):
        directory=root/scenario;deadline=time.monotonic()+600
        while not (directory/'ready.json').exists():
            if process.poll() is not None:raise ValueError('B1_CONTAINER_EXITED_BEFORE_READY')
            report=directory/'report.json'
            if report.exists() and json.loads(report.read_bytes()).get('status')=='FAILED':raise ValueError('B1_PROBE_FAILED:'+json.loads(report.read_bytes()).get('error','')[-3000:])
            if time.monotonic()>deadline:raise TimeoutError('B1_HOST_READY_TIMEOUT')
            time.sleep(1)
        ready=json.loads((directory/'ready.json').read_bytes())
        output=directory/'host';output.mkdir()
        entry=Path(DCAT).parent
        entry.joinpath('cfe.cnf').write_bytes((directory/'cfe.cnf').read_bytes())
        socketdir=sockets/scenario
        env=dict(os.environ,DCATPFI_VENV=VENV,DCAT_REFERENCE_HOST=str(source/'reference_host'),PATH=str(entry)+os.pathsep+VENV+'/bin'+os.pathsep+os.environ['PATH'],
            DCAT_L3=str(directory/'frontend-l3.json'),DCAT_SOCKET=ready['product_sockets']['18.api_half'],
            DCAT_EFFECT_SOCKET=str(socketdir/'effect.sock'),DCAT_DEMO_HTTP_SOCKET=str(socketdir/'inference.sock'),DEMONCAT_RUNTIME_DIR=str(output/'runtime'))
        env.pop('PYTHONPATH',None);env.pop('DCAT_SESSION',None)
        record=dict(scenario=scenario,entry=DCAT,frontend_on_host=True,commands=[],status='STARTED')
        def save():(output/'result.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
        def command(text,expected=0):
            proc=subprocess.run([DCAT,text],env=env,capture_output=True,timeout=600)
            i=len(record['commands']);(output/f'{i}-stdout.txt').write_bytes(proc.stdout);(output/f'{i}-stderr.txt').write_bytes(proc.stderr)
            record['commands'].append(dict(command=[DCAT,text],exit_code=proc.returncode,expected=expected,
                stdout_sha256=hashlib.sha256(proc.stdout).hexdigest(),stderr_sha256=hashlib.sha256(proc.stderr).hexdigest()))
            save()
            if proc.returncode not in (expected if isinstance(expected,tuple) else (expected,)):raise ValueError('B1_CLI_FAILED:'+text+':'+str(proc.returncode)+':'+proc.stdout.decode(errors='replace'))
            return proc.stdout.decode()
        active=None
        try:
            command('list fault');command('inject 99.unknown',4);command('inject 18.api_half 1',2)
            checks=[]
            for name in ('18.api_half','external.row14_int8_token_post'):
                env['DCAT_SOCKET']=ready['product_sockets'][name]
                before=http(socketdir/'inference.sock','POST','/v1/completions',dict(model='acceptance',prompt='What is 2 + 2? Reply with only the number.',max_tokens=4,temperature=0,seed=42,logprobs=5))
                shown=command('show '+name);command('inject '+name);active=name
                fault=http(socketdir/'inference.sock','POST','/v1/completions',dict(model='acceptance',prompt='What is 2 + 2? Reply with only the number.',max_tokens=4,temperature=0,seed=42,logprobs=5))
                status=command('query '+name);command('clean '+name);active=None
                after=http(socketdir/'inference.sock','POST','/v1/completions',dict(model='acceptance',prompt='What is 2 + 2? Reply with only the number.',max_tokens=4,temperature=0,seed=42,logprobs=5))
                audit=http(socketdir/'inference.sock','GET','/audit')
                from dcat_smoke import validate_audit
                validate_audit(audit['ranks'])
                if before['choices']!=after['choices']:raise ValueError('B1_OFF_NOT_EXACT:'+name)
                if any(r['permit_present'] for r in audit['formal']):raise ValueError('B1_PERMIT_PRESENT')
                if scenario=='unverified' and ('UNVERIFIED_ENVIRONMENT' not in shown or 'UNVERIFIED_ENVIRONMENT' not in status):raise ValueError('B1_UNVERIFIED_STATUS_NOT_PROPAGATED')
                checks.append(dict(mechanism=name,baseline=before,fault=fault,off=after,audit=audit,off_choices_exact=True))
            record['smoke']=checks
            if scenario=='normal':
                empty=[]
                for name in ('18.api_half','external.row14_int8_token_post'):
                    env['DCAT_SOCKET']=ready['product_sockets'][name]
                    command('inject '+name);active=name
                    closed=json.loads(command('clean '+name));active=None
                    if closed['recovery']['completed_requests']!=0 or closed['recovery']['recovery'].get('restored')is not True:
                        raise ValueError('REFERENCE_EMPTY_CYCLE_NOT_RESTORED')
                    empty.append(dict(mechanism=name,recovery=closed))
                record['empty_cycles']=empty;save()
                from b1_reference_stress import run as stress
                record['reference_stress']=stress(directory=output,socketdir=socketdir,ready=ready,env=env,command=command,http=http);save()
                demos=[]
                for row in (18,14,7):
                    mechanism={18:'18.variance_under4',14:'external.row14_int8_token_post',7:'external.module_input_gain'}[row]
                    demo=output/f'demo-row{row}';localenv=dict(env,DCAT_DEMO_OUTPUT=str(demo),DCAT_SOCKET=ready['product_sockets'][mechanism])
                    proc=subprocess.run(['/bin/sh',str(source/'tools/legacy-cfe-bin/demo.sh'),str(row)],env=localenv,capture_output=True,timeout=1500)
                    (output/f'demo-row{row}.stdout').write_bytes(proc.stdout);(output/f'demo-row{row}.stderr').write_bytes(proc.stderr)
                    demos.append(dict(row=row,exit_code=proc.returncode,path=str(demo)));record['demos']=demos;save()
                    if proc.returncode:raise ValueError('B1_DEMO_FAILED:'+str(row)+':'+proc.stdout.decode(errors='replace')[-1200:]+proc.stderr.decode(errors='replace'))
                # Math comparison and abnormal-answer review use preserved real
                # outputs, never fabricated terminal text or a numerical grade.
                record['demo_status']='COMPLETED_REQUIRES_EFFECT_AND_HISTORICAL_REVIEW'
            record['status']='PASSED';save();results.append(record)
            (directory/'host-complete.json').write_text(json.dumps(dict(status='PASSED',host_result_sha256=hashlib.sha256((output/'result.json').read_bytes()).hexdigest()))+'\n')
        except BaseException:
            record.update(status='FAILED',error=traceback.format_exc())
            if active:
                try:command('clean '+active)
                except Exception as error:record['cleanup_error']=repr(error)
            save();(directory/'host-complete.json').write_text(json.dumps(dict(status='FAILED',error=record['error']))+'\n');raise
    return results
