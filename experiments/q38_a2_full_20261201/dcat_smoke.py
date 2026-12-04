"""Real Unix-socket/CLI path on the current service, without granting admission.

The harness supplies an existing trusted client and its real inference sender.
The local L3 entry is explicitly CPU_PASSED/ACCEPTANCE_ONLY, never FORMAL_PASS.
The Worker still requires its independently installed acceptance permit.
"""
import hashlib,json,os,socket,struct,subprocess,sys,threading
from pathlib import Path


def validate_audit(rows, *, unpermitted=False):
    if (not isinstance(rows,list) or len(rows)!=2
            or any(type(r.get('rank')) is not int for r in rows)
            or sorted(r['rank'] for r in rows)!=[0,1]
            or any(type(r.get(k)) is not int or r[k]!=0 for r in rows
                   for k in ('leases','owners','bindings','wrappers'))
            or unpermitted and any(r.get('permit_present') is not False for r in rows)):
        raise RuntimeError('DCAT_SMOKE_ALL_RANK_AUDIT_NOT_ZERO')


def run(root, client, infer, audit, *, metadata_path='/source/dcatpfi_tools/metadata.json',other_client=None,read_only=False,formal_l3_path=None):
    from dcatpfi_tools.records import digest, export_cfe
    from demoncat.runtime.vllm_ascend.worker_extension.product_cli import TrustedProductSession
    root=Path(root);root.mkdir(exist_ok=False);root.chmod(0o750)
    installed=os.environ.get('DCAT_INSTALLED_SITE')
    installed_origin=None
    if installed:
        from installed_wheel_probe import observe
        installed_origin=observe()
        metadata_path=Path(installed)/'dcatpfi_tools/metadata.json'
    name=client.config.mechanism
    caps=client.capabilities()
    if not caps or len({c.get('registration_sha256') for c in caps})!=1:
        raise ValueError('DCAT_SMOKE_COMMON_IDENTITY_REQUIRED')
    if formal_l3_path is None and any(c.get('mode')!='PRODUCT_ACCEPTANCE_ONLY' or c.get('product_qualified') is not False for c in caps):
        raise ValueError('DCAT_SMOKE_ACCEPTANCE_ONLY')
    sha=caps[0]['registration_sha256']
    if not isinstance(sha,str) or len(sha)!=64:raise ValueError('DCAT_SMOKE_IDENTITY_MISSING')
    metadata=json.loads(Path(metadata_path).read_bytes())['mechanisms']
    meta=next(m for m in metadata if m['mechanism']==name)
    entry=dict(mechanism=name,class_id=meta['class_id'],deployment_sha256=sha,
        deployment_id=sha,deployment_identity='BLUE_A2_QWEN38_TP2_ACCEPTANCE_SMOKE',
        mode='PRODUCT_ACCEPTANCE_ONLY',implementation_status='CPU_PASSED',
        applicability='ACCEPTANCE_REQUIRED',qualification_granted=False,range=caps[0].get('range'))
    entry['registration_sha256']=digest(entry)
    entries=[entry];clients={'smoke':client};other_name=name
    if formal_l3_path is not None:
        if any(c.get('mode')!='PRODUCT_REGISTERED' or c.get('product_qualified') is not True for c in caps):raise ValueError('FORMAL_DCAT_ALL_RANK_QUALIFICATION_REQUIRED')
        rows=json.loads(Path(formal_l3_path).read_bytes())['records']
        entry=dict(next(r for r in rows if r['mechanism']==name))
        if any(c.get('admission_record_sha256')!=entry.get('admission_record_sha256') for c in caps):raise ValueError('FORMAL_DCAT_ADMISSION_TOKEN_MISMATCH')
        entry.pop('registration_sha256')
        entry.update(deployment_sha256=sha,deployment_id=sha,validated_range=entry.get('range'),range=caps[0]['range'])
        entry['registration_sha256']=digest(entry);entries=[entry]
    if other_client is not None:
        other_name=other_client.config.mechanism
        other_caps=other_client.capabilities()
        if any(c.get('registration_sha256')!=sha or c.get('mode')!='PRODUCT_ACCEPTANCE_ONLY' for c in other_caps):
            raise ValueError('DCAT_NEGATIVE_OTHER_DEPLOYMENT_MISMATCH')
        other_meta=next(m for m in metadata if m['mechanism']==other_name)
        other=dict(entry,mechanism=other_name,class_id=other_meta['class_id']);other.pop('registration_sha256')
        other['registration_sha256']=digest(other);entries.append(other);clients['other']=other_client
    l3=root/'acceptance-l3.json';l3.write_text(json.dumps(dict(records=entries)))
    cfe=root/'acceptance.cnf';cfe.write_text(export_cfe(metadata,entries,'PRODUCT_REGISTERED' if formal_l3_path else 'PRODUCT_ACCEPTANCE_ONLY')[0])
    binpath=root/'bin';binpath.mkdir()
    if installed:
        if any(not (Path(installed)/'bin'/n).is_file() for n in ('dcatpfi-product','dcatpfi-registry')):
            raise ValueError('INSTALLED_CONSOLE_SCRIPTS_REQUIRED')
    sockpath=root/'session.sock'
    # This isolated legacy-protocol fixture supplies explicit arguments. The
    # shipped r2 frontend discovers its service through the fixed index instead.
    for executable,module in [('dcatpfi-product','product'),('dcatpfi-registry','registry')]:
        expression='sys.argv[1:]'
        if module=='registry':
            expression=repr(['--metadata',str(metadata_path),'--l3-registry',str(l3)])+'+sys.argv[1:]+'+repr(['--socket',str(sockpath)])
        p=binpath/executable;p.write_text('#!'+sys.executable+'\nimport sys\nfrom dcatpfi_tools.'+module+' import main\nraise SystemExit(main('+expression+'))\n');p.chmod(0o700)
    env=dict(os.environ,PATH=str(binpath)+os.pathsep+os.environ['PATH'],DEMONCAT_RUNTIME_DIR=str(root/'runtime'))
    session=TrustedProductSession(clients,authorize_operator=lambda uid,action:uid==os.getuid() and (not read_only or action=='product_cli.list'))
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
        mode='PRODUCT_REGISTERED' if formal_l3_path else 'PRODUCT_ACCEPTANCE_ONLY',deployment_sha256=sha,owner=client.identity.owner,
        capabilities=caps,commands=[],qualification_granted=False)
    result['installed_wheel_host']=installed_origin
    def save():(root/'smoke.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    def command(text,*,registry=False,expected=0,code=None):
        args=[sys.executable,'-m','dcatpfi_tools.registry','--metadata',str(metadata_path),'--l3-registry',str(l3),*text.split(),'--socket',str(sockpath)] if registry else [sys.executable,'-m','dcatpfi_tools.dcat_compat',text,'--cfe',str(cfe)]
        proc=subprocess.run(args,
            env=env,capture_output=True,timeout=1810)
        index=len(result['commands'])
        stdout=root/(str(index)+'-stdout.txt');stderr=root/(str(index)+'-stderr.txt')
        stdout.write_bytes(proc.stdout);stderr.write_bytes(proc.stderr)
        result['commands'].append(dict(command=text,interface='registry' if registry else 'dcat',expected_exit=expected,expected_code=code,exit_code=proc.returncode,
            stdout_sha256=hashlib.sha256(proc.stdout).hexdigest(),stderr_sha256=hashlib.sha256(proc.stderr).hexdigest()))
        save()
        from dcatpfi_tools.presentation import read_saved_output
        original=read_saved_output(proc.stdout.decode('utf8'))
        if proc.returncode!=expected or code and code not in json.dumps(original):
            raise RuntimeError('DCAT_SMOKE_COMMAND_UNEXPECTED:'+text+':'+str(proc.returncode))
    try:
        command('list fault',code=name);command('show '+name,code=name)
        if read_only:
            result['audit']=audit()
            validate_audit(result['audit'],unpermitted=True)
            result['status']='READ_ONLY_ENTRY_PASSED';result['read_only']=True;save();return result
        if formal_l3_path:command('inject external.unregistered_formal_probe',expected=4)
        command('inject '+name)
        for registry in (False,True):
            command(('enable ' if registry else 'inject ')+name,registry=registry,expected=4,code='PRODUCT_SESSION_ALREADY_ACTIVE')
            if other_name!=name:
                command(('enable ' if registry else 'inject ')+other_name,registry=registry,expected=4,code='PRODUCT_SESSION_ALREADY_ACTIVE')
            if session.active is not client:raise RuntimeError('DCAT_DUPLICATE_ENABLE_CHANGED_ACTIVE_CLIENT')
        result['real_request']=infer();save()
        command('query '+name);command('clean '+name)
        for registry in (False,True):
            command(('disable ' if registry else 'clean ')+name,registry=registry,expected=4,code='PRODUCT_SESSION_NOT_ACTIVE')
        result['audit']=audit()
        validate_audit(result['audit'])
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
