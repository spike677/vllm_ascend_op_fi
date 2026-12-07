"""Exercise the installed CLI's preflight refusal behavior without a Worker."""
import hashlib,json,os,pathlib,subprocess,sys
root=pathlib.Path('/checks')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
base=[sys.executable,'-I','/checks/m_preflight.py','--identity','/checks/installed-identity.json',
      '--identity-sha256',sha(root/'installed-identity.json'),'--image-digest',
      'sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702',
      '--validation','/checks/validation.json','--validation-sha256',sha(root/'validation.json')]
cases=[('installed_ignores_pythonpath',{},0,None),('wrong_identity_sha',{'--identity-sha256':'f'*64},4,'STARTUP_IDENTITY_SHA_MISMATCH'),
       ('floating_image',{'--image-digest':'image:latest'},4,'IMAGE_DIGEST_REQUIRED'),
       ('wrong_validation_sha',{'--validation-sha256':'e'*64},4,'M2_VALIDATION_MANIFEST_SHA_MISMATCH'),
       ('missing_identity',{'--identity':'/checks/absent.json'},4,None)]
for name,kind,reason in [('unknown_recipe','recipe','M_PREFLIGHT_UNKNOWN_RECIPE'),('b8_without_eight_inputs','b8','M2_B8_EIGHT_PROMPTS_REQUIRED')]:
    value=json.loads((root/'validation.json').read_bytes())
    if kind=='recipe':value['recipes']['not.a.real.recipe']='text'
    else:value['profiles']['b8']['request']['prompt']='one prompt'
    p=root/(name+'.input.json');p.write_text(json.dumps(value))
    cases.append((name,{'--validation':str(p),'--validation-sha256':sha(p)},4,reason))
rows=[]
for name,changes,code,reason in cases:
    args=list(base)
    for key,value in changes.items():args[args.index(key)+1]=value
    output=root/(name+'.json');args+=['--output',str(output)]
    env=dict(os.environ,PYTHONPATH='/candidate/source')
    run=subprocess.run(args,capture_output=True,text=True,timeout=20,env=env)
    (root/(name+'.stdout')).write_text(run.stdout);(root/(name+'.stderr')).write_text(run.stderr)
    result=json.loads(output.read_bytes())
    assert run.returncode==code,(name,run.returncode,run.stdout,run.stderr)
    assert not result['npu_verified'] and not result['qualification_granted']
    if reason:assert reason in result.get('reason',''),(name,result)
    if code==0:assert all('/site-packages/' in p for p in result['imports'])
    rows.append(dict(name=name,exit_code=code,reason=result.get('reason'),receipt_sha256=sha(output)))
(root/'cases-review.json').write_text(json.dumps(dict(status='PASSED',cases=rows,npu_verified=False),indent=2)+'\n')
print(json.dumps(dict(status='PASSED',cases=len(rows),npu_verified=False)))
