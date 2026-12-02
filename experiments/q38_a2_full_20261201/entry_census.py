"""All configured product entries, without permit, enable or fault requests."""
import json,traceback
from pathlib import Path


def worker_audit(worker):
    from shared_profile_control import idle
    from demoncat.runtime.vllm_ascend.worker_extension.deployment_acceptance import _BLUE
    if not hasattr(worker,'_demoncat_worker_fault_runtime'):
        # Discovery creates the Runtime lazily; no provider is installed here.
        worker.demoncat_capabilities()
    result=idle(worker)
    result['permit_present']=hasattr(worker,_BLUE)
    if result['permit_present']:raise ValueError('ENTRY_CENSUS_PERMIT_PRESENT')
    return result


def expected_range(profile):
    from profile_plan import PROFILES
    if profile not in PROFILES:raise ValueError('ENTRY_PROFILE_UNKNOWN')
    return dict(max_context=8192 if profile=='text_8192_tokens4' else 1024,
        max_tokens=16 if profile=='text_1024_tokens16' else 4,
        max_num_seqs=8 if profile=='text_1024_batch8_tokens4' else 1,
        single_chunk=True,image_grid=[1,4,4] if profile=='vision_deterministic_64_tokens4' else None)


def check_caps(rows,name,profile):
    if len(rows)!=2 or len({r.get('registration_sha256') for r in rows})!=1:
        raise ValueError('ENTRY_CAPABILITY_TWO_RANK_COMMON_IDENTITY_REQUIRED')
    for row in rows:
        sha=row.get('registration_sha256')
        if not isinstance(sha,str) or len(sha)!=64 or any(c not in '0123456789abcdef' for c in sha):
            raise ValueError('ENTRY_CAPABILITY_IDENTITY_REQUIRED')
        if (row.get('mechanism')!=name or row.get('mode')!='PRODUCT_ACCEPTANCE_ONLY'
                or row.get('product_qualified') is not False or row.get('range')!=expected_range(profile)):
            raise ValueError('ENTRY_CAPABILITY_NAME_MODE_OR_RANGE_MISMATCH')
    return True


def candidate_snapshot(repo,native_directory):
    """Attest inspected bytes without presenting them as a frozen release."""
    import hashlib
    from frozen_snapshot import NATIVE_FILES
    from source_snapshot import source_files
    from dcatpfi_tools.frozen_identity import implementation_manifest,tool_manifest,digest
    from dcatpfi_tools.records import canonical
    repo=Path(repo);native_directory=Path(native_directory)
    old=json.loads((repo/'experiments/q38_a2_full_20261201/frozen-implementation-20261202.json').read_bytes())
    native={role:native_directory/name for role,name in NATIVE_FILES.items()}
    current=implementation_manifest(repo,native);tool=tool_manifest(repo)
    if current['native']!=old['manifest']['native']:raise ValueError('ENTRY_NATIVE_IDENTITY_CHANGED')
    files=source_files(repo)
    for name in set(current['files'])|set(tool['files']):files[name]=(repo/name).read_bytes()
    for role,path in native.items():files['native/'+NATIVE_FILES[role]]=path.read_bytes()
    raw=(native_directory/'dcat-native-build.json').read_bytes();metadata=json.loads(raw)
    if (hashlib.sha256(raw).hexdigest()!='c61f1a27a78e27d65cb714f786a5f1015d64754550460027097ad0b04a973ea9'
            or metadata.get('library_sha256')!=current['native']['postwrite']['sha256'] or metadata.get('cann')!='9.1.0'):
        raise ValueError('ENTRY_NATIVE_SIDECAR_CHANGED')
    files['native/dcat-native-build.json']=raw
    identities=dict(status='UNFROZEN_ENTRY_CENSUS_ONLY',qualification_granted=False,
        candidate_implementation_sha256=digest(current),tool_manifest_sha256=digest(tool))
    files['entry-census-identity.json']=canonical(dict(identities,implementation=current,tools=tool))+b'\n'
    return files,identities


def census(ex,root,profile,factories,audit):
    from profile_plan import PROFILES
    from dcat_smoke import run
    if set(factories)!=set(PROFILES[profile]):raise ValueError('ENTRY_ALL_PROFILE_NAMES_REQUIRED')
    record=dict(schema='dcat.profile.entry_census.v1',profile=profile,qualification_granted=False,
        no_permit=True,no_enable=True,entries=[],before=audit())
    target=Path(root)/'entry-census.json'
    def save():target.write_text(json.dumps(record,indent=2)+'\n')
    def forbidden(*args,**kwargs):raise AssertionError('ENTRY_CENSUS_INJECTION_OR_CANARY_FORBIDDEN')
    for name in PROFILES[profile]:
        row=dict(mechanism=name,expected_range=expected_range(profile));record['entries'].append(row)
        try:
            client=factories[name]();row['capabilities']=client.capabilities();row['members']=client.members
            if sorted(m.get('rank',-1) for m in client.members)!=[0,1]:raise ValueError('ENTRY_WORKER_RANKS_REQUIRED')
            check_caps(row['capabilities'],name,profile)
            row['dcat']=run(Path(root)/('entry-'+name),client,forbidden,audit,read_only=True)
            row['status']='PASSED'
        except Exception:row.update(status='GAP',error=traceback.format_exc())
        finally:
            row['audit']=audit();save()
    record['after']=audit();record['status']='PASSED' if all(r['status']=='PASSED' for r in record['entries']) else 'GAPS_FOUND'
    save();return record


def shared(ex,root,profile,names,descriptors,suite):
    from shared_profile_sites import config_for
    from demoncat.runtime.vllm_ascend.worker_extension.product_host import ProductClient
    from demoncat.runtime.vllm_ascend.worker_extension.persistent_product_host import PersistentProductClient
    from demoncat.runtime.vllm_ascend.worker_extension.persistent_ingress import PersistentIngress
    def forbidden(*args,**kwargs):raise AssertionError('ENTRY_CENSUS_CONTROL_FORBIDDEN')
    def factory(name):
        config=config_for(name,descriptors[name])
        if descriptors[name][0]=='persistent':
            return PersistentProductClient(ex,config,operator='v2-example',ingress=PersistentIngress(
                validate_request=forbidden,drain_backend=forbidden),run_canary=forbidden,
                canary_request={'tokens':4},control_boundary=forbidden,timeout=120)
        return ProductClient(ex,config,profile=name,operator='product-acceptance',run_canary=forbidden,drain=forbidden,timeout=120)
    return census(ex,root,profile,{n:lambda n=n:factory(n) for n in names},
        lambda:ex.collective_rpc('entry_census_audit'))
