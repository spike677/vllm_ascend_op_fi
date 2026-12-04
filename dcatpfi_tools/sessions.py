import json,os,re,stat,tempfile,subprocess
from pathlib import Path
from .records import Refusal,load,hexsha
from .product import LIMIT
FIELDS=('mechanism','mode','registration_sha256','admission_record_sha256','product_qualified','range','named_variant','registration_issue','external_provider','environment_status','environment_admission','status','reasons')
def directory():return Path(os.environ.get('DEMONCAT_RUNTIME_DIR','/run/demoncat'))/'sessions'
def socket_stat(path):
    p=Path(path)
    if not p.is_absolute():raise Refusal('SOCKET_ABSOLUTE_PATH_REQUIRED',5)
    s=p.lstat()
    if not stat.S_ISSOCK(s.st_mode) or stat.S_ISLNK(s.st_mode) or s.st_mode&0o022:raise Refusal('SOCKET_TYPE_OR_PERMISSION_INVALID',5)
    return s

def invoke(cli,path,action,mechanism=None):
    if cli is None:
        from .product import invoke as direct
        body=direct(str(path),action,mechanism)
        if body['exit_code']:raise Refusal(body.get('error','PRODUCT_REFUSED'),body['exit_code'])
        return body
    args=[cli,'fault',action,'--socket',str(path)]
    if action=='enable':args+=['--fault-id',mechanism]
    try:r=subprocess.run(args,capture_output=True,text=True,encoding='utf8',timeout=1810)
    except subprocess.TimeoutExpired:raise Refusal('PRODUCT_TRANSPORT_TIMEOUT',5) from None
    if len(r.stdout.encode())>LIMIT:raise Refusal('PRODUCT_RESPONSE_TOO_LARGE',5)
    try:body=json.loads(r.stdout)
    except ValueError:raise Refusal('PRODUCT_JSON_INVALID',5) from None
    if not isinstance(body,dict) or body.get('schema')!='demoncat.product.cli.v1' or type(body.get('exit_code')) is not int or body['exit_code'] not in (0,4,5) or r.returncode!=body['exit_code']:raise Refusal('PRODUCT_PROTOCOL_INVALID',5)
    if r.returncode:raise Refusal(body.get('error','PRODUCT_REFUSED'),r.returncode)
    return body

def handshake(cli,path):
    before=socket_stat(path);body=invoke(cli,path,'list');after=socket_stat(path)
    if (before.st_ino,before.st_uid,before.st_gid)!=(after.st_ino,after.st_uid,after.st_gid):raise Refusal('SESSION_STALE',5)
    candidates=body.get('candidates')
    if not isinstance(candidates,list) or not candidates:raise Refusal('CAPABILITIES_EMPTY',5)
    for row in candidates:
        # TrustedProductSession already compares all rank capabilities. Retain
        # optional raw rank evidence and verify again when supplied.
        ranks=row.get('ranks')
        if ranks and any({f:x.get(f) for f in FIELDS}!={f:row.get(f) for f in FIELDS} for x in ranks):raise Refusal('RANK_CAPABILITY_MISMATCH',5)
        if row.get('mode') not in ('PRODUCT_REGISTERED','PRODUCT_ACCEPTANCE_ONLY') or not hexsha(row.get('registration_sha256')):raise Refusal('CAPABILITY_IDENTITY_MISSING',5)
    identities={(x['mode'],x['registration_sha256']) for x in candidates}
    if len(identities)!=1:raise Refusal('SESSION_DEPLOYMENT_IDENTITY_AMBIGUOUS',5)
    mode,sha=identities.pop()
    return before,dict(mode=mode,deployment_sha256=sha,candidates=candidates)

def match_records(records, info):
    matched=[]
    for candidate in info.get('candidates',[]):
        if candidate.get('status')=='MECHANISM_NOT_APPLICABLE':
            if candidate.get('product_qualified') is not False or not candidate.get('reasons'):
                raise Refusal('UNAVAILABLE_ITEM_PROOF_REQUIRED',5)
            matched.append(dict(mechanism=candidate['mechanism'],mode=info['mode'],
                implementation_status='UNAVAILABLE',applicability='NOT_APPLICABLE',
                qualification_granted=False,live_projection_only=True,
                deployment_sha256=info['deployment_sha256'],reasons=candidate['reasons'],
                message=candidate.get('message')))
            continue
        environment=candidate.get('environment_admission')
        if candidate.get('environment_status')=='UNVERIFIED_ENVIRONMENT':
            if (type(environment) is not dict or environment.get('environment_status')!='UNVERIFIED_ENVIRONMENT'
                    or environment.get('qualification_granted') is not False or candidate.get('product_qualified') is not False
                    or not hexsha(environment.get('registry_sha256'))
                    or not hexsha(environment.get('reference_l3_sha256'))):
                raise Refusal('UNVERIFIED_ENVIRONMENT_PROOF_INVALID',5)
            available=environment.get('technical',{}).get('applicable') is True
            if available and not hexsha(candidate.get('admission_record_sha256')):
                raise Refusal('UNVERIFIED_ADMISSION_IDENTITY_MISSING',5)
            # A live projection, never saved or digested as a formal L3 record.
            matched.append(dict(mechanism=candidate['mechanism'],mode=info['mode'],
                implementation_status='UNVERIFIED_ENVIRONMENT',qualification_granted=False,
                applicability='AVAILABLE' if available else 'NOT_APPLICABLE',
                deployment_sha256=info['deployment_sha256'],
                environment_admission=environment,live_projection_only=True))
            continue
        admission=candidate.get('admission_record_sha256')
        for record in records:
            if record.get('mechanism')!=candidate.get('mechanism') or record.get('mode')!=info.get('mode'):continue
            if admission is not None:
                if not hexsha(admission):raise Refusal('ADMISSION_RECORD_IDENTITY_INVALID',5)
                if record.get('admission_record_sha256')!=admission:continue
            elif record.get('deployment_sha256')!=info.get('deployment_sha256'):continue
            matched.append(record)
    return matched

def write_session(path,name,cli,records,output=None):
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,80}',name):raise Refusal('SESSION_NAME_INVALID',2)
    s,info=handshake(cli,path)
    matches=match_records(records,info)
    import datetime
    selected=matches[0] if matches else {}
    row=dict(schema='demoncat.session.v1',session_name=name,socket_path=str(path),deployment_id=selected.get('deployment_id',info['deployment_sha256']),deployment_identity=selected.get('deployment_identity',info['deployment_sha256']),deployment_sha256=info['deployment_sha256'],mode=info['mode'],service_uid=s.st_uid,service_gid=s.st_gid,socket_inode=s.st_ino,pid=None,started_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
    dst=Path(output) if output else directory()/(name+'.json');dst.parent.mkdir(parents=True,exist_ok=True,mode=0o750)
    if dst.parent.is_symlink() or dst.is_symlink():raise Refusal('SESSION_SYMLINK_REFUSED',5)
    os.chmod(dst.parent,0o750)
    fd,temp=tempfile.mkstemp(dir=dst.parent,prefix='.session-')
    try:
        with os.fdopen(fd,'w',encoding='utf8') as f:json.dump(row,f,ensure_ascii=False,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
        os.chmod(temp,0o640);os.replace(temp,dst);os.chmod(dst,0o640)
    finally:
        if os.path.exists(temp):os.unlink(temp)
    return row

def read_session(path):
    if path.is_symlink() or path.stat().st_mode&0o022:raise Refusal('SESSION_FILE_PERMISSION_INVALID',5)
    row=load(path)
    if row.get('schema')!='demoncat.session.v1':raise Refusal('SESSION_SCHEMA_INVALID',5)
    s=socket_stat(row['socket_path'])
    if (s.st_ino,s.st_uid,s.st_gid)!=(row.get('socket_inode'),row.get('service_uid'),row.get('service_gid')):raise Refusal('SESSION_STALE',5)
    return row

def select(explicit=None,name=None,cli='dcatpfi-product',required=True):
    path=explicit or os.environ.get('DCAT_SOCKET');row=None
    if path:
        _,info=handshake(cli,path);return dict(session_name=name or 'explicit',socket_path=str(path),deployment_identity=info['deployment_sha256'],**info)
    if name:
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,80}',name):raise Refusal('SESSION_NAME_INVALID',2)
        row=read_session(directory()/(name+'.json'))
    else:
        valid=[]
        for p in sorted(directory().glob('*.json')):
            try:valid.append(read_session(p))
            except (OSError,ValueError):continue
        if len(valid)>1:raise Refusal('MULTIPLE_SESSIONS_USE_SESSION',2)
        if valid:row=valid[0]
    if row is None:
        if required:raise Refusal('NO_PRODUCT_SESSION',5)
        return None
    _,info=handshake(cli,row['socket_path'])
    if row['mode']!=info['mode'] or row['deployment_sha256']!=info['deployment_sha256']:raise Refusal('会话已失效',5)
    return dict(row,**info)
