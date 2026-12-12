"""Single Qwen3 attention class-patch retry. Does not edit the installed product."""
import inspect
import sys

PATCH='vllm_ascend.patch.worker.patch_qwen3vl'
FN='forward_with_split_qkv_rmsnorm_mrope'
CLASS='vllm.model_executor.models.qwen3.Qwen3Attention'
SOURCE='vllm_ascend/patch/worker/patch_qwen3vl.py'
SHA='b1993f3da4205c93bef5145fef3bffc1a7e5b52671cb11514495e77a37e7313c'


def check(obj,mod):
    fun=getattr(mod,FN,None)
    method=getattr(obj,'forward',None)
    if not (mod and type(obj) is getattr(mod,'Qwen3Attention',None)
            and inspect.isfunction(fun) and fun.__module__==PATCH and fun.__qualname__==FN
            and 'forward' not in vars(obj) and inspect.getattr_static(type(obj),'forward') is fun
            and inspect.ismethod(method) and method.__self__ is obj and method.__func__ is fun
            and not any(callable(getattr(obj,k,None)) for k in ('forward_oot','_forward_method'))):
        raise ValueError('QWEN3_ATTENTION_CALLABLE_MISMATCH')
    return fun


def bind(registry,role,obj,c):
    rule=registry.role(role)
    if role!='decoder.generic_activation' or c.qualified(type(obj))!=CLASS:
        raise c.UnreviewedPath('WRONG_COMPONENT')
    try:fun=check(obj,sys.modules.get(PATCH))
    except ValueError as e:raise c.UnreviewedPath(str(e)) from e
    impl=registry.source(type(obj),expected=rule['implementations'][CLASS]['sha256'])
    registry.rules['sources'][SOURCE]=SHA
    info=registry.source(fun,expected=SHA)
    if info['path']!=SOURCE:raise c.UnreviewedPath('UNREVIEWED_QWEN3_PATCH_PATH')
    return dict(registry='dcat.component-registry.v1',image_digest=registry.image_digest,
        role=role,type=CLASS,mro=[c.qualified(cls) for cls in type(obj).__mro__],implementation=impl,
        callables={'forward':dict(module=PATCH,qualname=FN,**info)},quant_method=None,
        protocols=[p['component'] for p in rule['protocols']],binding_phase=rule['binding_phase'],
        source_review='M1_SOURCE_RULE_BOUND',qualification=rule['qualification'],qualification_granted=False)


def main():
    import json,hashlib,types
    from pathlib import Path
    from prepare_roles import build,P,upload
    # Verify only the selected method is accepted; never import or run framework plugins on the PC.
    def stub(self):pass
    stub.__module__=PATCH
    stub.__qualname__=FN
    cls=type('Qwen3Attention',(),{'forward':stub})
    mod=types.SimpleNamespace(Qwen3Attention=cls,**{FN:stub})
    assert check(cls(),mod) is stub
    for mut in ({'forward':cls().forward},{'_forward_method':stub},{'forward_oot':stub}):
        obj=cls()
        vars(obj).update(mut)
        try:check(obj,mod)
        except ValueError:continue
        raise AssertionError(mut)
    name='dcat-blue-qwen3-026-1212-activation-r2'
    f=build('qwen3','026',name)
    plan=json.loads(f['plan.json'])
    first=P/'qwen3-026-1212-v5-review.json'
    report=json.loads(first.read_bytes())
    assert report['first_attempt'] and report['forecast_sha']==plan['frozen_sha256']
    todo=[r['internal_name'] for r in report['rows'] if r['outcome']=='REFUSED_BEFORE_ARM'
          and 'M2_COMPONENT_CALLABLE_BINDING_CHANGED:forward' in r.get('code','')]
    assert len(todo)==7 and all(n.startswith('generic.activation.') for n in todo)
    plan.update(resume_subset=todo,is_first_attempt=False,previous_receipt_sha=hashlib.sha256(first.read_bytes()).hexdigest())
    f['plan.json']=json.dumps(plan).encode()
    f['activation_retry.py']=Path(__file__).read_bytes()
    target=b'            return super().bind(role,obj)'
    assert f['lab_registry.py'].count(target)==1
    f['lab_registry.py']=f['lab_registry.py'].replace(target,b"""            import activation_retry
            if role=='decoder.generic_activation' and c.qualified(type(obj))==activation_retry.CLASS:
                return activation_retry.bind(self,role,obj,c)
"""+target)
    compile(f['lab_registry.py'],'lab_registry.py','exec')
    print(name,len(todo))
    if sys.argv[1:]==['--start']:upload(name,f)


if __name__=='__main__':main()
