"""Deployment-owned formal L3 admission; never installed through public RPC.

The deployment pins the reviewed registry SHA and supplies a live host probe.
L3 status alone grants nothing without an exact runtime and hardware identity.
"""
from copy import deepcopy
from dataclasses import dataclass,field
from pathlib import Path
from importlib import metadata
import hashlib,json
from .deployment_authorization import authority_for
from .deployment_acceptance import observe_deployment,_BLUE
from .product_registration import digest
from .serving_context import require

ATTRIBUTE='_demoncat_formal_l3'
FIELDS=('hardware_device_name','driver','firmware','cann','torch','torch_npu','vllm',
        'vllm_ascend','model_config_sha256','quant_model_description_sha256',
        'safetensors_index_sha256','tp','eager')

@dataclass(frozen=True)
class Registry:
    authority: object
    document: dict
    sha256: str
    observe_host: object
    native_paths: dict
    environment_events: dict=field(default_factory=dict)


RUNTIME_PACKAGES=('demoncat.runtime','fault_injection','dcatpfi_tools','demoncat_fault39',
                  'native_execution_strategy','engineering_closure')

def implementation_identity():
    """Hash the actual imported implementation, including authorization/reviewers."""
    from importlib.util import find_spec
    files={}
    for name in RUNTIME_PACKAGES:
        spec=find_spec(name)
        roots=list(spec.submodule_search_locations or ()) if spec is not None else []
        require(len(roots)==1,'FORMAL_INSTALLED_PACKAGE_AMBIGUOUS:'+name)
        root=Path(roots[0]).resolve()
        for path in sorted(root.rglob('*')):
            if path.suffix not in ('.py','.json') or '__pycache__' in path.parts:continue
            if not path.is_file():continue
            require(not path.is_symlink() and path.resolve().is_relative_to(root),'FORMAL_RUNTIME_SOURCE_ESCAPE')
            files[name+'/'+path.relative_to(root).as_posix()]=hashlib.sha256(path.read_bytes()).hexdigest()
    return digest(files)


def identity(worker,observe_host):
    actual=observe_deployment(worker,worker.model_runner.model)
    host=observe_host(worker)
    require(type(host) is dict and host.get('rank')==worker.rank
            and host.get('hardware_logical_device')==actual['hardware_logical_device']
            and host.get('source')=='LIVE_TRUSTED_HOST_PROBE','FORMAL_HOST_IDENTITY_UNPROVEN')
    require(actual.get('live_config_matches_file') is True,'FORMAL_LIVE_MODEL_CONFIG_DRIFT')
    actual.update(driver=host.get('driver'),firmware=host.get('firmware'))
    actual['cann']=actual['cann'][0] if len(actual.get('cann',[]))==1 else None
    for key,package in (('vllm','vllm'),('vllm_ascend','vllm-ascend')):
        try:actual[key]=metadata.version(package)
        except metadata.PackageNotFoundError:actual[key]=None
    result={k:actual.get(k) for k in FIELDS}
    require(all(v is not None and v!='' and v!={} for v in result.values()),'FORMAL_IDENTITY_FIELD_MISSING')
    require(type(result['tp']) is int and result['tp']>0 and type(result['eager']) is bool,'FORMAL_PARALLEL_IDENTITY_INVALID')
    return result,actual


def validate(document):
    from dcatpfi_tools.records import verify_l3,hexsha
    v2=type(document) is dict and document.get('schema')=='dcat.product.formal_l3.v2'
    require(type(document) is dict and set(document)==({'schema','source','runtime_sha256',
        'implementation_sha256','native_sha256','transition','records'} | ({'technical_review'} if v2 else set())),'FORMAL_REGISTRY_SCHEMA')
    require(document['schema'] in ('dcat.product.formal_l3.v1','dcat.product.formal_l3.v2')
        and document['source'] in ('BLUE_COMBINATION','YELLOW_DEDICATED_INSTANCE')
        and all(hexsha(document[k]) for k in ('runtime_sha256','implementation_sha256')),'FORMAL_REGISTRY_IDENTITY')
    transition=document['transition']
    require(type(transition) is dict and transition.get('reviewed') is True
        and transition.get('target_implementation_sha256')==document['implementation_sha256']
        and hexsha(transition.get('review_sha256')),'FORMAL_REVIEWED_TRANSITION_REQUIRED')
    require(type(document['native_sha256']) is dict and set(document['native_sha256'])=={'postwrite','hccl_quant','hccl_observe'}
        and all(hexsha(v) for v in document['native_sha256'].values()),'FORMAL_NATIVE_IDENTITY_REQUIRED')
    rows=document['records'];require(type(rows) is list and rows,'FORMAL_RECORDS_REQUIRED')
    require(all(type(r) is dict and set(r)=={'l3','environment'} for r in rows),'FORMAL_RECORD_SCHEMA')
    verify_l3([r['l3'] for r in rows])
    for r in rows:
        l3=r['l3'];env=r['environment']
        require(l3.get('mode')=='PRODUCT_REGISTERED' and l3.get('implementation_status')=='FORMAL_PASS'
            and l3.get('applicability')=='AVAILABLE' and l3.get('qualification_granted') is True
            and l3.get('release_chain') and l3.get('admission'),'FORMAL_PASS_REQUIRED')
        require(l3.get('implementation_sha256')==transition.get('source_implementation_sha256'),
                'FORMAL_TRANSITION_SOURCE_MISMATCH')
        require(type(env) is dict and all(env.get(k) is not None and env[k]!='' and env[k]!={} for k in FIELDS),
                'FORMAL_IDENTITY_FIELD_MISSING')
        require(type(env['tp']) is int and env['tp']==2 and env['eager'] is True,'FORMAL_PARALLEL_IDENTITY_INVALID')
        require(all(hexsha(env[k]) for k in ('model_config_sha256','quant_model_description_sha256'))
            and type(env['safetensors_index_sha256']) is dict
            and all(type(k) is str and k.endswith('.safetensors.index.json') and hexsha(v) for k,v in env['safetensors_index_sha256'].items()),
            'FORMAL_MODEL_SHA_INVALID')
        require(l3.get('expected_ranks')==list(range(env['tp'])),'FORMAL_EXPECTED_RANKS_INVALID')
        require(all(type(env[k]) is str and env[k].strip() for k in FIELDS if k not in ('tp','eager','safetensors_index_sha256')),'FORMAL_IDENTITY_VALUE_INVALID')
    if v2:
        from .environment_admission import validate_review
        validate_review(document['technical_review'],{r['l3']['mechanism'] for r in rows})
    return document


def install(worker,*,authority,operator,path,expected_sha256,observe_host,native_paths):
    require(authority_for(worker) is authority and authority is not None
        and authority.authorize_operator(operator,'install_formal_l3') is True,'FORMAL_TRUSTED_INITIALIZER_REQUIRED')
    require(not hasattr(worker,ATTRIBUTE) and not hasattr(worker,_BLUE),'FORMAL_ALREADY_BOUND_OR_MIXED_PERMIT')
    runtime=getattr(worker,'_demoncat_worker_fault_runtime',None)
    require(runtime is None or not runtime._leases and not runtime._tenants,'FORMAL_INSTALL_BEFORE_ATTACHMENT')
    require(callable(observe_host),'FORMAL_LIVE_HOST_PROBE_REQUIRED')
    raw=Path(path).read_bytes();require(hashlib.sha256(raw).hexdigest()==expected_sha256,'FORMAL_REGISTRY_SHA_MISMATCH')
    doc=validate(json.loads(raw));v2=doc['schema']=='dcat.product.formal_l3.v2'
    require(doc['source']==authority.source or v2 and doc['source']=='BLUE_COMBINATION'
            and authority.source=='YELLOW_DEDICATED_INSTANCE','FORMAL_SOURCE_MISMATCH')
    require(doc['runtime_sha256']==implementation_identity(),'FORMAL_IMPLEMENTATION_MISMATCH')
    actual,_=identity(worker,observe_host)
    if not v2:
        require(any(all(r['environment'][k]==actual[k] for k in FIELDS) for r in doc['records']),
                'FORMAL_COMBINATION_NOT_REGISTERED')
        check_native(doc,native_paths)
    else:
        require(type(native_paths) is dict,'FORMAL_NATIVE_PATHS_REQUIRED')
    setattr(worker,ATTRIBUTE,Registry(authority,deepcopy(doc),expected_sha256,observe_host,dict(native_paths)))
    return dict(status='FORMAL_L3_INSTALLED',registry_sha256=expected_sha256,rank=worker.rank,
                implementation_sha256=doc['implementation_sha256'])


def check_native(document,paths):
    require(type(paths) is dict and set(paths)==set(document['native_sha256']),'FORMAL_NATIVE_PATHS_REQUIRED')
    for role,path in paths.items():
        require(hashlib.sha256(Path(path).read_bytes()).hexdigest()==document['native_sha256'][role],
                'FORMAL_NATIVE_IDENTITY_MISMATCH:'+role)


def state(worker):
    value=getattr(worker,ATTRIBUTE,None)
    if value is None:return None
    require(type(value) is Registry and authority_for(worker) is value.authority,'FORMAL_AUTHORITY_CHANGED')
    return value


def registered_for(worker,mechanism,*,expected_sha=None):
    s=state(worker);require(s is not None,'FORMAL_REGISTRY_NOT_INSTALLED')
    require(not hasattr(worker,_BLUE),'PRODUCT_REGISTRATION_MODE_MIXED_WITH_PERMIT')
    require(s.document['runtime_sha256']==implementation_identity(),'FORMAL_IMPLEMENTATION_MISMATCH')
    v2=s.document['schema']=='dcat.product.formal_l3.v2'
    if not v2:check_native(s.document,s.native_paths)
    actual,observed=identity(worker,s.observe_host)
    rows=[r for r in s.document['records'] if r['l3']['mechanism']==mechanism]
    require(len(rows)==1,'PRODUCT_COMBINATION_NOT_REGISTERED')
    row=rows[0];differences=[k for k in FIELDS if row['environment'][k]!=actual[k]]
    environment=None
    if v2:
        environment=environment_assessment(worker,mechanism,actual=actual)
        require(environment['technical']['applicable'],
                'MECHANISM_NOT_APPLICABLE:'+','.join(environment['technical']['reasons']))
    else:
        require(not differences,'PRODUCT_REGISTRATION_IDENTITY_MISMATCH:'+','.join(differences))
    token=digest(dict(registry=s.sha256,l3=row['l3']['registration_sha256']))
    if environment and environment['environment_status']=='UNVERIFIED_ENVIRONMENT':
        token=digest(dict(registry=s.sha256,l3=row['l3']['registration_sha256'],unverified_actual=actual))
    require(expected_sha is None or expected_sha==token,'PRODUCT_REGISTRATION_IDENTITY_MISMATCH:record_sha256')
    return dict(record_sha256=token,actual=observed,source=s.authority.source,
        evidence=dict(l3_registration_sha256=row['l3']['registration_sha256'],registry_sha256=s.sha256),
        mode='PRODUCT_REGISTERED',validated_range=deepcopy(row['environment'].get('range')),
        formal_l3=True,**(dict(environment_admission=environment,
            qualification_granted=environment['qualification_granted']) if environment else {}))


def environment_assessment(worker,mechanism,*,actual=None):
    """Read-only admission/audit view, including unavailable mechanisms."""
    s=state(worker)
    if s is None or s.document['schema']!='dcat.product.formal_l3.v2':return None
    rows=[r for r in s.document['records'] if r['l3']['mechanism']==mechanism]
    require(len(rows)==1,'PRODUCT_COMBINATION_NOT_REGISTERED')
    if actual is None:actual,_=identity(worker,s.observe_host)
    from .environment_admission import decision
    result=decision(worker,mechanism,rows[0]['environment'],actual,FIELDS,
        s.document['technical_review'].get(mechanism),s.native_paths,s.document['native_sha256'])
    result.update(reference_source=s.document['source'],registry_sha256=s.sha256,
                  reference_l3_sha256=rows[0]['l3']['registration_sha256'])
    if s.environment_events.get(mechanism)!=result:
        import logging
        logging.getLogger(__name__).info('DCAT_ENVIRONMENT_ADMISSION %s',
            json.dumps(dict(rank=worker.rank,mechanism=mechanism,**result),ensure_ascii=False,sort_keys=True))
        s.environment_events[mechanism]=deepcopy(result)
    return result


def audit_environment(worker):
    s=state(worker)
    if s is None or s.document['schema']!='dcat.product.formal_l3.v2':return None
    return dict(rank=worker.rank,registry_sha256=s.sha256,
                schema='dcat.environment.admission.audit.v1',
                observations=deepcopy(s.environment_events),
                note='Read-only admission observations; not new formal qualification')
