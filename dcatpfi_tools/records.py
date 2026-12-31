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

_CLI_COMPAT = {
    'pfi_op_input_precision': 'vision.operand_quant',
    'pfi_act_fake_requant': 'quant.activation_requant',
    'pfi_act_faulty_requant': 'quant.activation_requant',
    'pfi_w_faulty_requant': 'weight.requant_bias',
    'pfi_kv_rope_quant_loss': 'kv.key_quant.int4.token_post',
    'pfi_kv_update_misdirect': 'kv.misdirect.in_block',
    'pfi_op_exponential': 'sampling.exponential_noise',
}


def selector(name):
    """Normalize only the public CLI operand, never a receipt, permit or RPC key."""
    if name.startswith('pfi_'):
        from .service_paired_commands import standard_names
        entry = standard_names().get(name)
        return entry[0] if entry else _CLI_COMPAT.get(name, name)
    return unsection(name)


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

# Capability observations share the L3 record vocabulary. Only generate() and
# verify_evidence() may turn a human-approved record into a registration.
CONDITIONS=('component_protocol','producer_consumer','sharing','unique_boundary','lifecycle_recovery')

def deployment_key(identity):
    from .frozen_identity import content_identity
    content=identity.get('package_content',{})
    if not isinstance(content,dict) or content_identity(content,content)['state']!='MATCH':
        raise Refusal('PACKAGE_CONTENT_PENDING')
    for k in ('image_sha256','model_config_sha256','adapter_sha256'):
        if not hexsha(identity.get(k)):raise Refusal('CONTENT_PENDING:'+k)
    launch=identity.get('launch')
    if not isinstance(launch,dict) or type(launch.get('tp'))!=int or launch['tp']<1:
        raise Refusal('LAUNCH_IDENTITY_REQUIRED')
    return digest({k:v for k,v in identity.items() if k not in ('software','versions','version_labels')})

COSTS=('直接复用','只改映射','需新增适配','确实不适用')

def dummy_model(identity):
    args=identity['launch'].get('arguments',[])
    return '--load-format=dummy' in args or any(a=='--load-format' and b=='dummy' for a,b in zip(args,args[1:]))

def check_deployment(name):
    import os
    config=os.environ.get('DCAT_CAPABILITY_DEPLOYMENT')
    if not config:return None
    cfg=load(config)
    db=CapabilityRecords(cfg['path'],cfg['slot'],cfg['deployment_identity'])
    return db.require_enable(name)


def selected_trial(row):
    attempts=[a for a in row['attempts'] if not a.get('audit_only')]
    if not attempts:return {}
    if 'site' not in attempts[-1]:return attempts[-1]
    # Never retain a successful result for a site after a failed retest.
    latest={a['site']:a for a in attempts if 'site' in a}
    for site in row['prediction']['trials']:
        if latest.get(site,{}).get('passed'):return latest[site]
    return attempts[-1]


def dimensions(row):
    p=row['prediction']
    trial=selected_trial(row)
    ok=trial.get('passed') and p['open']
    level='未确认'
    if row['implementation_status']=='FORMAL_PASS':
        level='正式登记'
    elif ok and row['implementation_status']=='DEV_VERIFIED':
        if dummy_model(row['deployment_identity']) or trial['origin']=='BLUE':level='小样实测'
        else:level='目标硬件实测'
    elif not trial and p['open'] and all(v=='SATISFIED' for v in p['conditions'].values()):
        level='静态满足'
    formal=bool(ok and trial.get('dcat_receipts'))
    return dict(cost=row.get('cost','直接复用' if p['open'] else '需新增适配'),
                verification=level,entry='正式 dcat 入口' if formal else '开发试验扩展')

class CapabilityRecords:
    """Single writer for one named deployment slot, with immutable failed attempts."""
    def __init__(self,path,slot,identity):
        self.path=Path(path)
        self.slot=slot
        self.identity=identity
        self.key=deployment_key(identity)
        self.size=identity['launch']['tp']

    def _read(self):
        if not self.path.exists():return dict(schema='demoncat.capability.records.v1',slots={},records=[])
        data=load(self.path)
        if data['schema']!='demoncat.capability.records.v1':raise Refusal('CAPABILITY_SCHEMA')
        return data

    def _write(self,stage,name,action):
        import os,tempfile
        self.path.parent.mkdir(parents=True,exist_ok=True)
        lock=self.path.with_suffix(self.path.suffix+'.lock')
        with lock.open('x') as held:
            try:
                data=self._read()
                if stage=='S2' and data['slots'].get(self.slot)!=self.key:
                    for old in data['records']:
                        if old['slot']==self.slot:old['stale']=True
                    data['slots'][self.slot]=self.key
                if data['slots'].get(self.slot)!=self.key:raise Refusal('STALE_DEPLOYMENT')
                rows=[r for r in data['records'] if r['slot']==self.slot and r['deployment_sha256']==self.key
                      and r['mechanism']==name and not r['stale']]
                if len(rows)>1:raise Refusal('DUPLICATE_MECHANISM')
                if not rows:
                    if stage!='S2':raise Refusal('RECOGNITION_REQUIRED')
                    row=dict(slot=self.slot,mechanism=name,deployment_sha256=self.key,
                             deployment_identity=self.identity,stale=False,attempts=[],first_failure=None,
                             recent=None,implementation_status='PENDING_REVIEW')
                    data['records'].append(row)
                else:row=rows[0]
                action(row)
                row.update(dimensions(row))
                with tempfile.NamedTemporaryFile(dir=self.path.parent,delete=False) as tmp:
                    tmp.write(canonical(data)+b'\n')
                    tmp.flush()
                    os.fsync(tmp.fileno())
                os.replace(tmp.name,self.path)
                return row
            finally:
                held.close()
                lock.unlink()

    def recognize(self,name,*,conditions,reason,native=None,source=None,sites=None,cost=None,forecast=None):
        if cost is not None and cost not in COSTS and not (forecast and cost=='待核'):raise Refusal('ADAPTATION_COST')
        checks=('executed','representation','recovery') if name.startswith('generic.') else CONDITIONS
        def normalize(c):
            if set(c)!=set(checks):raise Refusal('CONDITIONS_REQUIRED')
            result={k:('SATISFIED' if v else 'VIOLATED') if type(v)==bool else v for k,v in c.items()}
            if any(v not in ('SATISFIED','VIOLATED','UNKNOWN') for v in result.values()):
                raise Refusal('INVALID_CONDITION')
            return result
        if forecast:
            from .position_matcher import evaluate
            if sites:
                rated=evaluate(sites)
                expected={'SATISFIED':'MATCHED','UNKNOWN':'UNKNOWN','VIOLATED':'INCOMPATIBLE'}[rated['state']]
                if (forecast['state']!=expected or forecast['trials']!=rated['trials'] or
                        forecast['candidate']!=rated['candidate']):raise Refusal('FORECAST_DRIFT')
                if expected=='INCOMPATIBLE' and not all(x.get('evidence') for x in sites):
                    raise Refusal('INCOMPATIBILITY_EVIDENCE')
            else:
                if (not hexsha(source) or not reason or forecast['state'] not in ('NOT_APPLICABLE','NO_MATCHER')
                        or forecast['trials'] or forecast['candidate'] or conditions):
                    raise Refusal('MISSING_PROTOCOL')
                if forecast['state']=='NOT_APPLICABLE' and forecast.get('absence')!={'no_image_input':True,'tower_candidates':0}:
                    raise Refusal('ABSENCE_EVIDENCE')
                prediction=dict(forecast,open=False,conditions={},source=source)
                def absent(r):
                    if r.get('prediction') and r['prediction']!=prediction:raise Refusal('PREDICTION_FROZEN')
                    r.update(prediction=prediction,stages=['S2'],cost=cost)
                return self._write('S2',name,absent)
        conditions=normalize(conditions)
        if not hexsha(source) or not reason:raise Refusal('S0_SOURCE_REQUIRED')
        sites=sites or [dict(site='default',checks=conditions)]
        if len(set(s['site'] for s in sites))!=len(sites) or normalize(sites[0]['checks'])!=conditions:
            raise Refusal('INVALID_SELECTION')
        ok=any('VIOLATED' not in normalize(s['checks']).values() for s in sites)
        if ok and 'VIOLATED' in conditions.values():raise Refusal('VIOLATED_SITE_SELECTED')
        if native is not None:
            ok=ok and native.get('loaded') is True and bool(native.get('symbols')) and all(
                v is True for v in native['symbols'].values())
        prediction=dict(open=ok,reason=reason,conditions=conditions,native=native,source=source,sites=sites)
        if forecast:prediction=dict(forecast,**prediction)
        def update(r):
            if cost is not None:
                if r.get('cost',cost)!=cost:raise Refusal('ADAPTATION_COST_CONFLICT')
                r['cost']=cost
            if r.get('prediction')==prediction:return
            if r.get('prediction'):raise Refusal('PREDICTION_FROZEN')
            r.update(prediction=prediction,stages=['S0','S1','S2'])
        return self._write('S2',name,update)

    def validate(self,name,workers,*,evidence,origin,dcat_receipts=None,site=None):
        if dcat_receipts is not None and (set(dcat_receipts)!= {'inject','query','clean'} or
                not all(hexsha(x) for x in dcat_receipts.values()) or len(set(dcat_receipts.values()))!=3):
            raise Refusal('DCAT_RECEIPTS_REQUIRED')
        if dummy_model(self.identity):
            workers=[dict(w,effect=None,token_changed=w.get('token_changed',w.get('effect'))) for w in workers]
        if not hexsha(evidence) or origin not in ('BLUE','YELLOW'):raise Refusal('S3_EVIDENCE')
        ranks=[w.get('rank') for w in workers]
        if any(type(i)!=int or not 0<=i<self.size for i in ranks) or len(set(ranks))!=len(ranks):
            raise Refusal('WORKER_IDENTITY')
        missing=sorted(set(range(self.size))-set(ranks))
        fields=('opened','read','restored')
        def verified(w):
            if w.get('failed')!=0 or (not dummy_model(self.identity) and type(w.get('effect')) is not bool):return False
            if w.get('non_owner'):
                return (name=='b3.row12.vocabulary_collapse' and w.get('opened') is True and
                        w.get('restored') is True and (w.get('vocab_start',0)>12 or 0<=w.get('vocab_start',-1)<w.get('vocab_end',11)<=10) and
                        w.get('writes')==w.get('reads')==w.get('changed')==0)
            return (all(w.get(k) is True for k in fields) and w.get('writes',0)>0 and
                    w['writes']==w.get('reads') and w.get('changed',0)>0)
        ok=not missing and any(not w.get('non_owner') for w in workers) and all(map(verified,workers))
        attempt=dict(evidence=evidence,origin=origin,workers=sorted(workers,key=lambda x:x['rank']),
                     missing=missing,passed=ok)
        if dcat_receipts is not None:attempt['dcat_receipts']=dcat_receipts
        def update(r):
            if 'trials' in r['prediction']:
                if site not in r['prediction']['trials'] or any(w.get('site')!=site for w in workers):
                    raise Refusal('UNPLANNED_SITE')
                attempt['site']=site
            for a in r['attempts']:
                if a['evidence']==evidence:
                    if a!=attempt:raise Refusal('EVIDENCE_CONFLICT')
                    return
            r['attempts'].append(attempt)
            if 'S3' not in r['stages']:r['stages'].append('S3')
            if not ok and not r['first_failure']:r['first_failure']=attempt
            r['implementation_status']='DEV_VERIFIED' if selected_trial(r)['passed'] and r['prediction']['open'] else 'EVIDENCE_SUPPLEMENT'
        return self._write('S3',name,update)

    def observe(self,name,event):
        if event.get('action') not in ('inject','clean') or type(event.get('exit_code'))!=int:raise Refusal('DAILY_EVENT')
        def update(r):
            r['recent']=event
            if event['exit_code'] or event.get('recovery_required'):
                r['implementation_status']='EVIDENCE_SUPPLEMENT'
        return self._write('DAILY',name,update)

    def rows(self):
        data=self._read()
        if data['slots'].get(self.slot)!=self.key:return {}
        return {r['mechanism']:r for r in data['records'] if r['slot']==self.slot and
                not r['stale'] and r['deployment_sha256']==self.key}

    def require_enable(self,name):
        row=self.rows().get(name)
        if row is None:raise Refusal('RECOGNITION_REQUIRED')
        p=row['prediction']
        if not p['open']:raise Refusal('DEPLOYMENT_UNSUPPORTED')
        if row['implementation_status']=='EVIDENCE_SUPPLEMENT':raise Refusal('REVIEW_REQUIRED')
        if p.get('state')=='UNKNOWN' or dummy_model(self.identity):
            trial=selected_trial(row)
            if not trial.get('passed') or row['implementation_status'] not in ('FORMAL_PASS','DEV_VERIFIED'):
                raise Refusal('ADMIN_TRIAL_REQUIRED')
            if dummy_model(self.identity) and not trial.get('dcat_receipts'):
                raise Refusal('DUMMY_DEVELOPMENT_ONLY')
            return trial.get('site')

    def proposal(self,name):
        r=self.rows()[name]
        if r['implementation_status']!='DEV_VERIFIED' or not selected_trial(r).get('passed'):
            raise Refusal('VERIFICATION_REQUIRED')
        return dict(schema='demoncat.l3.proposal.v1',decision='PENDING_REVIEW',record=r,
                    record_sha256=digest(r),qualification_granted=False)

    def display(self,bindings=None,name=None):
        lines=['故障变体 | 能否开启 | 写入 | 实际消费 | 输出变化 | 恢复 | 适配成本 | 验证程度 | 入口']
        for key,r in sorted(self.rows().items()):
            if name and key!=name:continue
            a=selected_trial(r)
            issues=[]
            if bindings is not None:
                for rank in range(self.size):
                    error=bindings.get(rank,{}).get(key,'未返回绑定')
                    if error:issues.append(f'rank{rank} {error}')
            verified=r['implementation_status']=='DEV_VERIFIED'
            opened='能' if verified and bindings is not None and not issues else (
                '已验证，待绑定' if verified and not issues else '待验证' if not a and r['prediction']['open'] and not issues else '否')
            written=consumed=impact=restored='待核'
            if a:
                for rank in a['missing']:issues.append(f'rank{rank} 缺失')
                for w in a['workers']:
                    if w.get('reason'):issues.append("rank%d %s"%(w['rank'],w['reason']))
                if not a['missing']:
                    owners=[w for w in a['workers'] if not w.get('non_owner')]
                    written='是' if owners and all(w.get('writes',0)>0 for w in owners) else '未证实'
                    consumed='是' if owners and all(w.get('read') for w in owners) else '未证实'
                    changes={w.get('token_changed' if dummy_model(self.identity) else 'effect') for w in a['workers']}
                    if changes=={True}:impact='是'
                    if changes=={False}:impact='否'
                if not a['missing'] and all(w.get('restored') is True for w in a['workers']):restored='已恢复'
            if not r['prediction']['open']:issues.append(r['prediction']['reason'])
            if r['implementation_status']=='EVIDENCE_SUPPLEMENT':issues.append('需复核')
            dims=dimensions(r)
            if dummy_model(self.identity) and dims['entry']=='开发试验扩展' and verified:opened='仅小样'
            if r['prediction'].get('state')=='UNKNOWN' and not a:opened='未验证，需管理员试注入'
            lines.append(' | '.join([key,opened,written,consumed,impact,restored,*dims.values()])+('  '+' / '.join(issues) if issues else ''))
            if name and 'trials' in r['prediction']:
                past={x['site']:x['passed'] for x in r['attempts']}
                for pos in r['prediction']['sites']:
                    k=pos['site']
                    verdict=('通过' if past[k] else '未通过') if k in past else pos['state']
                    lines.append('  '+k+' · '+verdict)
        if len(lines)>1 and dummy_model(self.identity):lines.append('小样 dummy 权重，输出变化只作为已消费的旁证')
        if len(lines)==1:lines.append('身份待核或部署已变化，请重新识别和验证')
        return lines
