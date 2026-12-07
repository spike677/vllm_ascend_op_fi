"""Installed-only M startup preflight. Does not contact Worker or initialize ACL."""
import argparse,hashlib,importlib.metadata,json,pathlib,sys

def check(args):
    import fault_injection.b3.environment_runtime as environment
    import dcatpfi_tools
    from dcatpfi_tools.b3_validation_requests import ValidationRequests
    from dcatpfi_tools.b3_public_names import PUBLIC
    roots=(pathlib.Path(environment.__file__).parent,pathlib.Path(dcatpfi_tools.__path__[0]))
    if any(not {'site-packages','dist-packages'}.intersection(p.parts) for p in roots):
        raise ValueError('M_PREFLIGHT_INSTALLED_IMPORTS_REQUIRED')
    files={}
    for root,pattern,prefix in zip(roots,('*.py','b3_*.py'),('fault_injection.b3','dcatpfi_tools')):
        for file in root.glob(pattern):
            module=prefix if file.stem=='__init__' else prefix+'.'+file.stem
            files[module]=hashlib.sha256(file.read_bytes()).hexdigest()
    software={}
    for name in ('torch','torch-npu','vllm','vllm-ascend','transformers'):
        try:software[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:software[name]=None
    identity=environment.startup_identity(args.identity,args.identity_sha256,args.image_digest,software,files)
    if identity['status']!='PASS':raise ValueError('M_PREFLIGHT_'+identity['reason'])
    async def forbidden(*unused):raise AssertionError('PREFLIGHT_MUST_NOT_RUN_INFERENCE')
    validation=ValidationRequests(args.validation,args.validation_sha256,forbidden)
    if validation.error:raise ValueError(validation.error)
    allowed={n for value in PUBLIC.values() for n in value['internal_names']}
    unknown=sorted(set(validation.plans)-allowed)
    if unknown:raise ValueError('M_PREFLIGHT_UNKNOWN_RECIPE:'+','.join(unknown))
    if not validation.plans:raise ValueError('M_PREFLIGHT_EMPTY_VALIDATION_PLAN')
    return dict(status='PRECHECK_PASSED_NOT_RUNTIME_VALIDATED',identity=identity['evidence'],
        imports=[str(p) for p in roots],profiles={n:p['profile'] for n,p in validation.plans.items()},
        validation_manifest_sha256=args.validation_sha256,worker_contacted=False,
        inference_requested=False,permit_installed=False,npu_verified=False,qualification_granted=False)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('identity','identity-sha256','image-digest','validation','validation-sha256','output'):
        parser.add_argument('--'+name,required=True)
    args=parser.parse_args()
    try:result=check(args);code=0
    except Exception as error:result=dict(status='REFUSED',reason=str(error),npu_verified=False,qualification_granted=False);code=4
    pathlib.Path(args.output).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(result,ensure_ascii=False));raise SystemExit(code)
