"""Real Unix-socket/CLI path on the current service, without granting admission.

The harness supplies an existing trusted client and its real inference sender.
The local L3 entry is explicitly CPU_PASSED/ACCEPTANCE_ONLY, never FORMAL_PASS.
The Worker still requires its independently installed acceptance permit.
"""
import hashlib,json,os,socket,struct,subprocess,sys,threading
from pathlib import Path


def run(root, client, infer, audit, *, metadata_path='/source/dcatpfi_tools/metadata.json'):
    from dcatpfi_tools.records import digest, export_cfe
    from demoncat.runtime.vllm_ascend.worker_extension.product_cli import TrustedProductSession
    root=Path(root);root.mkdir(exist_ok=False);root.chmod(0o750)
    name=client.config.mechanism
    caps=client.capabilities()
    if not caps or len({c.get('registration_sha256') for c in caps})!=1:
        raise ValueError('DCAT_SMOKE_COMMON_IDENTITY_REQUIRED')
    if any(c.get('mode')!='PRODUCT_ACCEPTANCE_ONLY' or c.get('product_qualified') is not False for c in caps):
        raise ValueError('DCAT_SMOKE_ACCEPTANCE_ONLY')
    sha=caps[0]['registration_sha256']
    if not isinstance(sha,str) or len(sha)!=64:raise ValueError('DCAT_SMOKE_IDENTITY_MISSING')
    metadata=json.loads(Path(metadata_path).read_bytes())['mechanisms']
    meta=next(m for m in metadata if m['mechanism']==name)
    entry=dict(mechanism=name,class_id=meta['class_id'],deployment_sha256=sha,
        deployment_id=sha,deployment_identity='BLUE_A2_QWEN38_TP2_ACCEPTANCE_SMOKE',
        mode='PRODUCT_ACCEPTANCE_ONLY',implementation_status='CPU_PASSED',
        applicability='ACCEPTANCE_REQUIRED',qualification_granted=False)
    entry['registration_sha256']=digest(entry)
    l3=root/'acceptance-l3.json';l3.write_text(json.dumps(dict(records=[entry])))
    cfe=root/'acceptance.cnf';cfe.write_text(export_cfe(metadata,[entry],'PRODUCT_ACCEPTANCE_ONLY')[0])
    binpath=root/'bin';binpath.mkdir()
    for executable,module in [('dcatpfi-product','product'),('dcatpfi-registry','registry')]:
        p=binpath/executable;p.write_text('#!'+sys.executable+'\nfrom dcatpfi_tools.'+module+' import main\nraise SystemExit(main())\n');p.chmod(0o700)
    env=dict(os.environ,PATH=str(binpath)+os.pathsep+os.environ['PATH'],DCAT_L3=str(l3),
        DCAT_METADATA=str(metadata_path),DEMONCAT_RUNTIME_DIR=str(root/'runtime'))
    sockpath=root/'session.sock';env['DCAT_SOCKET']=str(sockpath)
    session=TrustedProductSession({'smoke':client},authorize_operator=lambda uid,action:uid==os.getuid())
    server=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);server.bind(str(sockpath));sockpath.chmod(0o600)
    server.listen(4);server.settimeout(.1);stop=threading.Event();errors=[]
    def serve():
        while not stop.is_set():
            try:connection,_=server.accept()
            except socket.timeout:continue
            except OSError:return
            try:
                with connection:
                    connection.settimeout(1810)
                    _,uid,_=struct.unpack('3i',connection.getsockopt(socket.SOL_SOCKET,socket.SO_PEERCRED,12))
                    request=connection.makefile('rb').readline(1048577)
                    reply=session.dispatch(json.loads(request),principal=uid)
                    connection.sendall(json.dumps(reply,allow_nan=False).encode()+b'\n')
            except Exception as error:errors.append(repr(error))
    thread=threading.Thread(target=serve,daemon=True);thread.start()
    result=dict(schema='dcat.compat.real_service.smoke.v1',mechanism=name,
        mode='PRODUCT_ACCEPTANCE_ONLY',deployment_sha256=sha,owner=client.identity.owner,
        capabilities=caps,commands=[],qualification_granted=False)
    def save():(root/'smoke.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    def command(text):
        proc=subprocess.run([sys.executable,'-m','dcatpfi_tools.dcat_compat',text,'--cfe',str(cfe)],
            env=env,capture_output=True,timeout=1810)
        index=len(result['commands'])
        stdout=root/(str(index)+'-stdout.txt');stderr=root/(str(index)+'-stderr.txt')
        stdout.write_bytes(proc.stdout);stderr.write_bytes(proc.stderr)
        result['commands'].append(dict(command=text,exit_code=proc.returncode,
            stdout_sha256=hashlib.sha256(proc.stdout).hexdigest(),stderr_sha256=hashlib.sha256(proc.stderr).hexdigest()))
        save()
        if proc.returncode:raise RuntimeError('DCAT_SMOKE_COMMAND_REFUSED:'+text+':'+str(proc.returncode))
    try:
        command('list fault');command('show '+name);command('inject '+name)
        result['real_request']=infer();save()
        command('query '+name);command('clean '+name)
        result['audit']=audit()
        if not result['audit'] or any(any(r.get(k)!=0 for k in ('leases','owners')) for r in result['audit']):
            raise RuntimeError('DCAT_SMOKE_AUDIT_NOT_ZERO')
        if errors:raise RuntimeError('DCAT_SMOKE_TRANSPORT_FAILED:'+repr(errors))
        result['status']='PASSED';save();return result
    except BaseException as error:
        result['status']='FAILED';result['error']=repr(error);save();raise
    finally:
        if session.active is not None:
            result['failure_cleanup']=session.dispatch(dict(schema='demoncat.product.cli.v1',action='disable'),principal=os.getuid());save()
        stop.set();server.close();thread.join(3)
        result['transport_errors']=errors;save()
        if thread.is_alive():raise RuntimeError('DCAT_SMOKE_DAEMON_DID_NOT_STOP')
