"""Offline source comparison for V4.1. No loads, RPC, grants or inference."""
from pathlib import Path
from hashlib import sha256
import json


CORE_032 = {
    "v1/engine/core.py": "458fd729771681b124d3a4d5b1c575f689bf789a5e0c8cc9f5c524eb6ec84f87",
    "v1/engine/core_client.py": "386b528a69029507f80a2df4d6df2a4fa6ba2ba811501dc3449ceea58b5cd90a",
    "v1/core/sched/scheduler.py": "d9a39870286c424cef2fc0730e24092ee3df67e848608e2278944846bab804ae",
    "v1/core/block_pool.py": "6d1e0d89b43e3b2ae396906b9c2f0551dbe192b60d05f8c1ca2d93a91bbbeea3",
    "v1/core/kv_cache_coordinator.py": "efd7193391197c555ebc0c8f2b593a6c4cb5b7da2978cd57414c0b71170f5971",
    "v1/core/encoder_cache_manager.py": "7ac571f00af4fb2ac7f0ef1206ca5c380043676adefd0cff242dd7142806dbc3",
    "config/parallel.py": "e8dcfb67c1ace957dcc7e12569ee62eb0f983aec3901fdef27c13014cea4b760",
    "v1/engine/async_llm.py": "3491dde64ef226b9f65e4341c944615cf6ebd23de3210293dc66767c4c18365c"
}

# Keep these independent. The same config.json occurs in both metadata sets.
REFERENCE_1017 = {
    'config.json': '43d3b2bc55626893d59275b32e04068c0fc916f5c382eb91de73bdbade9c88f7',
    'quant_model_description.json': '1bc65590c213a620738477020127e99a8df5394cfec284198005df33d526178c',
}
RESOURCE = 'v41_stack_034.json'
RESOURCE_SHA = '91bde7bb74c9a1ca920f46719826bce7978f96fbcaffc083439c11494c140b2f'


def upstream():
    resource=Path(__file__).with_name(RESOURCE)
    data=resource.read_bytes()
    if resource.is_symlink() or sha256(data).hexdigest()!=RESOURCE_SHA:
        raise ValueError('V41_UPSTREAM_RECORD')
    return json.loads(data)


def _measure(base,relative):
    """Only approved filenames. Keep local paths and source text out of the report."""
    try:
        target=(base/relative).resolve(strict=True)
        if not target.is_relative_to(base) or not target.is_file():
            return None,'OUTSIDE_OR_NONFILE'
        if target.stat().st_size>64<<20:
            return None,'FILE_LIMIT'
        h=sha256()
        with target.open('rb') as stream:
            for part in iter(lambda:stream.read(1<<18),b''):
                h.update(part)
        return h.hexdigest(),None
    except FileNotFoundError:
        return None,'MISSING'
    except (OSError,RuntimeError):
        return None,'UNREADABLE'


def _comparison(observed,expected):
    missing=[]
    changed=[]
    for key,value in expected.items():
        if not observed.get(key):
            missing.append(key)
        elif observed[key]!=value:
            changed.append(key)
    return dict(required=len(expected),matching=len(expected)-len(missing)-len(changed),
                missing=sorted(missing),changed=sorted(changed),exact=not (missing or changed))


def core_status(files):
    """Return diagnostic context on the old controller's byte mismatch only."""
    public=upstream()['files']
    exact=_comparison(files,CORE_032)
    if exact['exact']:
        return 'REFERENCE_032_CORE'
    expected={k:public['vllm/'+k] for k in CORE_032}
    if _comparison(files,expected)['exact']:
        return 'UPSTREAM_034_CORE_READ_ONLY'
    return 'UNREVIEWED_CORE_READ_ONLY'


def _metadata(actual,public):
    if actual==public:
        return 'PUBLIC_1214_METADATA'
    if actual==REFERENCE_1017:
        return 'REFERENCE_1017_METADATA'
    return 'UNVERIFIED_METADATA'


def compare(files,metadata,public):
    """Byte identities select evidence sets, never a live backend or a write permit."""
    from .service_moe_sources import SOURCES
    pins=upstream()
    target=pins['files']
    core={'vllm/'+p:v for p,v in CORE_032.items()}
    moe={n.replace('.','/')+'.py':v for n,v in SOURCES['v41'].items()}
    if not (core.keys() | moe.keys()) <= target.keys():
        raise ValueError('V41_SOURCE_SCOPE')
    def part(keys):
        return _comparison(files,{k:target[k] for k in keys})
    checks={
        'control':part(core),
        'experts':part(moe),
        'runner':part(('vllm_ascend/worker/worker.py','vllm_ascend/worker/v2/model_runner.py',
                       'vllm/v1/worker/gpu/model_runner.py','vllm_ascend/platform.py')),
        'dispatch':part(k for k in target if '/fused_moe/' in k or
                        k.endswith(('/ascend_forward_context.py','/hardware_profile.py'))),
        'reload':part(k for k in target if '/model_loader/' in k or
                      k.endswith(('/gpu_worker.py','/worker/worker.py','/model_runner.py'))),
        'all':part(target),
    }
    identity=_metadata(metadata,public)
    code=core_status({k:files.get('vllm/'+k) for k in CORE_032})
    reasons=[]
    if not checks['all']['exact']:
        reasons.append('SOURCE_DIFFERENCES_OR_MISSING')
    if identity!='PUBLIC_1214_METADATA':
        reasons.append('VERIFY_TARGET_METADATA')
    if code!='REFERENCE_032_CORE':
        reasons.append('REFERENCE_CONTROLLER_SOURCE_GUARD')
    reasons.extend(('V2_RUNTIME_UNBOUND','V41_PAIRED_EXPERT_TASK_UNAVAILABLE',
                    'CONFIRM_EFFECTIVE_CONFIG_AND_ENGINE_GROUPS','VERIFY_DISPATCH_AND_READERS',
                    'VERIFY_RECOVERY_BEFORE_WRITE'))
    return dict(schema=1,scope='v41_034_static_comparison',upstream_commits=pins['source_commits'],
                compared_034=checks,reference_032=dict(control=_comparison(files,core),
                                                        experts=_comparison(files,moe)),
                core=code,model=identity,metadata_sha256=metadata,source_sha256=files,
                site_confirmed=False,weights_verified=False,runner_bound=False,
                runner_candidate='v2' if checks['runner']['exact'] else None,
                required_next=reasons,actual_routing_proven=False,write_authorized=False,
                devices_used=False,recovery_proven=False,qualification_granted=False)


def inspect(*,vllm,ascend,model):
    from .service_projection_plan import installed
    manifest,plan=installed()
    public=plan['models']['v41']['metadata']
    roots={'vllm':Path(vllm).resolve(strict=True),'vllm_ascend':Path(ascend).resolve(strict=True)}
    model=Path(model).resolve(strict=True)
    files={}
    metadata={}
    errors={}
    for path in upstream()['files']:
        pkg,key=path.split('/',1)
        digest,reason=_measure(roots[pkg],key)
        if reason:
            errors[path]=reason
        else:
            files[path]=digest
    for key in sorted(set(public)|set(REFERENCE_1017)|{'model.safetensors.index.json'}):
        digest,reason=_measure(model,key)
        if reason:
            if reason!='MISSING':
                errors[key]=reason
        else:
            metadata[key]=digest
    result=compare(files,metadata,public)
    if any(k in errors for k in set(public)|set(REFERENCE_1017)|{'model.safetensors.index.json'}):
        result['model']='UNVERIFIED_METADATA'
        if 'VERIFY_TARGET_METADATA' not in result['required_next']:
            result['required_next'].append('VERIFY_TARGET_METADATA')
    return dict(result,errors=errors,manifest=manifest)


def main(argv=None):
    """A standalone, read-only inspection. Exit zero means report produced."""
    import argparse
    from importlib.util import find_spec
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--vllm',type=Path)
    parser.add_argument('--ascend',type=Path)
    args=parser.parse_args(argv)
    def directory(root,name):
        if root is not None:
            return root
        spec=find_spec(name)
        locations=tuple(spec.submodule_search_locations or ()) if spec else ()
        if len(locations)!=1:
            parser.error('pass the exact source directory for '+name)
        return Path(locations[0])
    result=inspect(vllm=directory(args.vllm,'vllm'),ascend=directory(args.ascend,'vllm_ascend'),
                   model=args.model)
    print(json.dumps(result,sort_keys=True))


if __name__=='__main__':
    main()
