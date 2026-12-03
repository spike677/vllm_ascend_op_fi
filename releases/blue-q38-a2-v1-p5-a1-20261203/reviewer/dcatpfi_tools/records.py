import hashlib,json,re
from .deployment_metadata import effect_absent,verify_census
from pathlib import Path
MODES={'PRODUCT_REGISTERED','PRODUCT_ACCEPTANCE_ONLY'}
COUNTS=('observed','eligible','attempted','applied','changed','consumed','restored','failed')
STATES={'PENDING_REVIEW','CPU_PASSED','DEV_VERIFIED','FORMAL_PASS','EVIDENCE_SUPPLEMENT','BLUE_DEVELOPMENT'}
class Refusal(ValueError):
    def __init__(self,message,code=4):super().__init__(message);self.code=code

def canonical(value):return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(value):return hashlib.sha256(canonical(value)).hexdigest()
def sha_file(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def hexsha(s):return isinstance(s,str) and re.fullmatch('[0-9a-f]{64}',s) is not None
def load(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def section(name):return 'm'+name.encode('utf8').hex()
def unsection(name):
    if not name.startswith('m'):return name
    try:
        result=bytes.fromhex(name[1:]).decode('utf8')
        if section(result)!=name:raise ValueError()
        return result
    except (ValueError,UnicodeError):return name

def validate_metadata(rows):
    names=set();aliases=set()
    for r in rows:
        n=r['mechanism'];c=r['class_id']
        if not isinstance(n,str) or not re.fullmatch(r'[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)+',n):raise Refusal('MECHANISM_NAME_INVALID')
        if n in names:raise Refusal('DUPLICATE_MECHANISM')
        names.add(n)
        pos,act=c.split('.')
        if pos not in 'WAOKSIRMCX' or act not in {'perturb','precision','accumulate','quant','address','storage','state','param','comm'}:raise Refusal('FAULT_CLASS_INVALID')
        for x in r.get('aliases',[]):
            if x in aliases:raise Refusal('ALIAS_COLLISION')
            aliases.add(x)
        if not r.get('coverage') or any(type(x.get('row')) is not int or not 1<=x['row']<=41 or x.get('type') not in {'native','reuse','phenomenon'} for x in r['coverage']):raise Refusal('COVERAGE_INVALID')
    if names&aliases:raise Refusal('ALIAS_CANONICAL_COLLISION')

def resolve(name,rows,available=None):
    name=unsection(name)
    choices=[r for r in rows if name==r['mechanism'] or name in r.get('aliases',[]) or (name.isdigit() and int(name) in [x['row'] for x in r['coverage']])]
    if name.isdigit() and available is not None:choices=[r for r in choices if r['mechanism'] in available]
    if not choices:raise Refusal('MECHANISM_UNKNOWN: use list --all')
    if len(choices)!=1:raise Refusal('AMBIGUOUS_ROW: '+','.join(r['mechanism'] for r in choices),2)
    return choices[0]

def verify_evidence(record,base,*,_acceptance_only=False):
    if record.get("release_chain") is not None:
        if _acceptance_only:raise Refusal("NESTED_RELEASE_CHAIN_REFUSED")
        from .release_chain import verify
        return verify(record,base)
    if effect_absent(record):raise Refusal('E0_CANNOT_REGISTER_FORMAL_PASS')
    verify_census(record,base)
    for key in ('result','effect','review','admission'):
        ev=record.get(key)
        if not isinstance(ev,dict) or not hexsha(ev.get('sha256')) or not ev.get('path'):raise Refusal('FORMAL_EVIDENCE_MISSING:'+key)
        path=Path(ev['path']);path=path if path.is_absolute() else base/path
        if not path.is_file() or sha_file(path)!=ev['sha256']:raise Refusal('EVIDENCE_SHA_MISMATCH:'+key)
    review_path=Path(record['review']['path']);review=load(review_path if review_path.is_absolute() else base/review_path)
    if review.get('status')!='PASSED':raise Refusal('REVIEW_NOT_PASSED')
    if effect_absent(review):raise Refusal('E0_CANNOT_REGISTER_FORMAL_PASS')
    effect_path=Path(record['effect']['path']);effect=load(effect_path if effect_path.is_absolute() else base/effect_path)
    if effect_absent(effect):raise Refusal('E0_CANNOT_REGISTER_FORMAL_PASS')
    if review.get('mechanism')!=record['mechanism']:raise Refusal('REVIEW_MECHANISM_MISMATCH')
    for field in ('implementation_sha256','deployment_sha256','mode'):
        if review.get(field)!=record.get(field):raise Refusal('REVIEW_IDENTITY_MISMATCH:'+field)
    p=Path(record['admission']['path']);ad=load(p if p.is_absolute() else base/p)
    ranks=ad.get('ranks');expected=record.get('expected_ranks')
    if (not expected or any(type(x) is not int or x<0 for x in expected)
        or len(set(expected))!=len(expected) or not isinstance(ranks,list)
        or any(type(x.get('rank')) is not int for x in ranks)
        or sorted(x.get('rank') for x in ranks)!=sorted(expected)):raise Refusal('RANK_SET_INVALID')
    group_owners=None;ownership_rows=[]
    for rank in ranks:
        if rank.get('implementation_sha256')!=record['implementation_sha256']:raise Refusal('RANK_IMPLEMENTATION_MISMATCH')
        for field in ('real_requests','rank_counts','real_consumer','off_exact','health_exact','audit_zero','negative_controls'):
            if rank.get(field) is not True:raise Refusal('ADMISSION_UNPROVEN:'+field)
        owners=rank.get('owners',[])
        if len(owners)!=2 or any(not isinstance(o,str) or not o for o in owners) or len(set(owners))!=2:raise Refusal('TWO_OWNERS_REQUIRED')
        if group_owners is None:group_owners=set(owners)
        if set(owners)!=group_owners:raise Refusal('RANK_OWNER_MISMATCH')
        scopes=rank.get('scopes',[])
        if len(scopes)!=2 or {s.get('owner') for s in scopes}!=set(owners):raise Refusal('OWNER_SCOPE_EVIDENCE_MISSING')
        for scope in scopes:
            counts=scope.get('coverage',{})
            if any(type(counts.get(k)) is not int or counts[k]<0 for k in COUNTS):raise Refusal('EIGHT_COUNTS_REQUIRED')
            guard=counts['eligible']==0
            if guard:
                if record['mechanism']!='external.row12_lm_head_weight' or counts['observed']<=0 or any(counts[k]!=0 for k in COUNTS if k!='observed'):
                    raise Refusal('COVERAGE_NOT_CLOSED')
                if scope.get('guard_reason')!='TARGET_VOCAB_ROWS_OWNED_BY_OTHER_RANK':raise Refusal('VOCAB_GUARD_REASON_REQUIRED')
            elif not (counts['observed']>=counts['eligible']>0 and counts['eligible']==counts['attempted']==counts['applied']==counts['consumed']==counts['restored'] and counts['changed']<=counts['applied'] and counts['failed']==0):raise Refusal('COVERAGE_NOT_CLOSED')
            if record['mechanism']=='external.row12_lm_head_weight':
                ownership=scope.get('vocab_ownership',{})
                start,end=ownership.get('start'),ownership.get('end')
                if (type(start) is not int or type(end) is not int or not 0<=start<end
                        or ownership.get('target_token_ids')!=[10,11,12]
                        or not hexsha(ownership.get('census_sha256'))):raise Refusal('VOCAB_OWNERSHIP_PROOF_REQUIRED')
                local=[x for x in (10,11,12) if start<=x<end]
                if (guard and local) or (not guard and local!=[10,11,12]):raise Refusal('VOCAB_GUARD_OWNERSHIP_CONTRADICTION')
                ownership_rows.append(dict(owner=scope['owner'],rank=rank['rank'],start=start,end=end,guard=guard,sha=ownership['census_sha256']))
            for field in ('real_requests','real_consumer','region_bytes_restored','off_exact','health_exact','resources_zero','audit_zero','negative_controls'):
                if scope.get(field) is not True:raise Refusal('OWNER_SCOPE_UNPROVEN:'+field)
            if not scope.get('request_ids') or any(not isinstance(x,str) or not x for x in scope['request_ids']):raise Refusal('REAL_REQUEST_IDS_REQUIRED')
    if ownership_rows:
        for owner in group_owners:
            rows=sorted((r for r in ownership_rows if r['owner']==owner),key=lambda r:r['start'])
            if (sum(not r['guard'] for r in rows)!=1 or len({r['sha'] for r in rows})!=1
                    or any(a['end']>b['start'] for a,b in zip(rows,rows[1:]))):raise Refusal('VOCAB_GROUP_OWNERSHIP_CONTRADICTION')
        for rank in expected:
            rows=[r for r in ownership_rows if r['rank']==rank]
            if len({(r['start'],r['end'],r['guard'],r['sha']) for r in rows})!=1:raise Refusal('VOCAB_OWNERSHIP_CHANGED_BETWEEN_OWNERS')
    for field in ('deployment_sha256','mode','mechanism'):
        if ad.get(field)!=record.get(field):raise Refusal('ADMISSION_IDENTITY_MISMATCH:'+field)
    from .consistency_gate import verify as verify_consistency
    verify_consistency(record,base,acceptance_only=_acceptance_only)

def generate(metadata,inputs,admissions,base):
    validate_metadata(metadata);by={r['mechanism']:r for r in inputs['records']}
    if len(by)!=len(inputs['records']):raise Refusal('DUPLICATE_L3_MECHANISM')
    if set(by)-{m['mechanism'] for m in metadata}:raise Refusal('L3_UNKNOWN_MECHANISM')
    frozen=inputs['implementation_sha256']
    if not hexsha(frozen):raise Refusal('FROZEN_IMPLEMENTATION_REQUIRED')
    result=[]
    for meta in metadata:
        if meta['mechanism'] not in by:continue
        r=dict(by[meta['mechanism']]);r.pop('registration_sha256',None)
        if r.get('class_id')!=meta['class_id'] or r.get('mode') not in MODES or r.get('implementation_status') not in STATES:raise Refusal('L3_SCHEMA_INVALID')
        if r.get('implementation_status')=='FORMAL_PASS':
            if r.get('implementation_sha256')!=frozen or r['mode']!='PRODUCT_REGISTERED':raise Refusal('FORMAL_IDENTITY_MISMATCH')
            if not hexsha(r.get('deployment_sha256')) or not r.get('deployment_id') or not r.get('deployment_identity'):raise Refusal('DEPLOYMENT_IDENTITY_MISSING')
            ad=admissions.get(r['mechanism'])
            if not ad or r.get('admission')!=ad:raise Refusal('ADMISSION_RECORD_MISMATCH')
            verify_evidence(r,Path(base))
        r['registration_sha256']=digest(r);result.append(r)
    return dict(schema='demoncat.registry.l3.v1',implementation_sha256=frozen,records=result)

def verify_l3(rows):
    seen=set()
    for r in rows:
        copy=dict(r);h=copy.pop('registration_sha256',None)
        if h!=digest(copy) or r['mechanism'] in seen:raise Refusal('L3_RECORD_DIGEST_OR_DUPLICATE')
        seen.add(r['mechanism'])

def export_cfe(metadata,records,mode):
    validate_metadata(metadata);verify_l3(records)
    if mode not in MODES:raise Refusal('CFE_MODE_INVALID')
    states={'FORMAL_PASS'} if mode=='PRODUCT_REGISTERED' else {'CPU_PASSED','DEV_VERIFIED'}
    by={r['mechanism']:r for r in records if r['mode']==mode and r['implementation_status'] in states and not effect_absent(r) and r.get('applicability') in ('AVAILABLE','ACCEPTANCE_REQUIRED') and (mode!='PRODUCT_REGISTERED' or r.get('admission'))}
    result=['# UTF-8 DemonCATPFI '+mode];used=set();row_aliases=set();included=[]
    for m in metadata:
        name=m['mechanism']
        if name not in by:result.append('# not exported: '+name);continue
        r=by[name];sec=section(name)
        if sec in used or unsection(sec)!=name:raise Refusal('SECTION_COLLISION')
        used.add(sec);included.append(name)
        fields=dict(desc='formal product registration' if mode=='PRODUCT_REGISTERED' else 'acceptance-only 未验收',mechanism=name,fault_class=m['class_id'],variant=m.get('variant',name.split('.',1)[1]),aliases=','.join(m.get('aliases',[])),deployment_identity=r['deployment_identity'],deployment_mode=mode,l3_record_sha256=r['registration_sha256'],acceptance_only=str(mode!='PRODUCT_REGISTERED').lower(),acceptance_status='FORMAL_PASS' if mode=='PRODUCT_REGISTERED' else 'NOT_ACCEPTED',shell_quote='true',params_json=json.dumps(m.get('parameters',{}),ensure_ascii=False,separators=(',',':')),socket_arg='',session_arg='',check_arg='',json_arg='',param_args='')
        result+=['','[ '+sec+' ]']
        for k,v in fields.items():
            if '\n' in str(v) or '\r' in str(v):raise Refusal('CFE_MULTILINE_VALUE')
            result.append(k+' = '+str(v))
        result+=['+ = dcatpfi-registry enable $mechanism$ #socket_arg# #session_arg# #check_arg# #param_args#','- = dcatpfi-registry disable $mechanism$ #socket_arg# #session_arg#','? = dcatpfi-registry status $mechanism$ #socket_arg# #session_arg# #json_arg#','c = dcatpfi-registry enable $mechanism$ --check #socket_arg# #session_arg#']
        row_aliases.update(x['row'] for x in m['coverage'])
    for row in sorted(row_aliases):
        sec=section(str(row))
        if sec in used:raise Refusal('ROW_ALIAS_COLLISION')
        used.add(sec)
        result+=['','[ '+sec+' ]',f'desc = {row} row alias',f'mechanism = {row}','row_only = true','+ = dcatpfi-registry enable $mechanism$ #socket_arg# #session_arg# #param_args#','- = dcatpfi-registry disable $mechanism$ #socket_arg# #session_arg#','? = dcatpfi-registry status $mechanism$ #socket_arg# #session_arg# #json_arg#']
    return '\n'.join(result)+'\n',included
