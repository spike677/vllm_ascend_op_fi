"""Read-only Worker census: prepare a catalogue, never install dispatchers."""
import hashlib,json
from .model_profile import feature_profile,mechanism_declaration,stored
from .model_roles import SemanticTargets
from .recipes import recipe
from .runtime import Runtime
from .stack import binding_observation


def unchanged_signature(model,runner):
    records=[]
    # All targets are the live framework modules; no user property evaluation.
    for path,module in model.named_modules():
        attrs=object.__getattribute__(module,'__dict__')
        methods={k:id(v) for k,v in attrs.items() if k in ('forward','compute_logits','_forward_method')}
        def tensor_stamp(t):
            try:version=t._version
            except RuntimeError:version=None
            return (id(t),t.untyped_storage().data_ptr(),version,tuple(t.shape),tuple(t.stride()),str(t.dtype))
        records.append((path,id(module),methods,
            [(k,tuple((i,id(fn)) for i,fn in attrs.get(k,{}).items())) for k in
             ('_forward_hooks','_forward_pre_hooks','_backward_hooks')],
            [(n,tensor_stamp(p)) for n,p in module.named_parameters(recurse=False)],
            [(n,tensor_stamp(p)) for n,p in module.named_buffers(recurse=False)]))
    attrs=object.__getattribute__(runner,'__dict__')
    records.append(('runner',{k:id(attrs[k]) for k in ('execute_model','sample_tokens') if k in attrs}))
    return records


def inspect_worker(worker,*,group=None,exchange=None):
    model=worker.model_runner.model;runner=worker.model_runner
    before=unchanged_signature(model,runner)
    r=Runtime(worker,mode='daily',group=group,exchange=exchange,readonly=True)
    after=unchanged_signature(model,runner)
    if before!=after:raise RuntimeError('V11_READONLY_SURVEY_MUTATED_BINDING_OR_PARAMETER')
    if r.owner is not None or r.hooks or r.dispatch_hooks or r.method_pins or r.permanent_bindings or r.global_bindings:
        raise RuntimeError('V11_READONLY_SURVEY_INSTALLED_STATE')
    resolver=SemanticTargets(model,r.modules,runner)
    native_postwrite=None
    if r.native_config:
        from .stack_probe import probe_native,POSTWRITE_SYMBOLS
        native_postwrite=probe_native(r.native_config['path'],r.native_config['sha256'],POSTWRITE_SYMBOLS)
    rows={}
    for name,value in r.catalogue.items():
        definition,sha=recipe(name)
        rows[name]=dict(catalogue=value,declaration=mechanism_declaration(definition,sha),
                       technical_applicability='AVAILABLE_AT_STARTUP' if value.get('supported') else 'NEEDS_ADAPTATION',
                       actual_consumer_observed=False,qualified=False)
        if definition['kind'].startswith('native_') and native_postwrite and native_postwrite['status']!='SYMBOLS_PRESENT':
            rows[name]['technical_applicability']='NEEDS_ADAPTATION'
            rows[name]['native_probe_reason']=native_postwrite.get('reason',native_postwrite['status'])
    from .survey_compare import compare_runtime
    target_comparison=compare_runtime(r)
    report=dict(schema='dcat.readonly-survey.v1',rank=r.rank,members=list(r.group.members),
        boot_id=r.boot_id,feature_profile=feature_profile(resolver,group=r.group),
        stack=r.stack_adapter.report(),recipes=rows,
        bindings={'execute_model':binding_observation(runner,'execute_model'),
                  'sample_tokens':binding_observation(runner,'sample_tokens'),
                  'compute_logits':binding_observation(model,'compute_logits')},
        native_hccl=r.hccl_native,native_postwrite=native_postwrite,c22_target_comparison=target_comparison,
        readonly_verified=True,permit_installed=False,
        fault_binding_installed=False,qualified=False)
    report['sha256']=hashlib.sha256(json.dumps(report,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return report


def combine(reports,expected_members):
    members=list(expected_members)
    ranks=[r.get('rank') for r in reports]
    valid=(bool(members) and len(set(members))==len(members) and len(ranks)==len(members)
           and len(set(ranks))==len(ranks) and set(ranks)==set(members)
           and all(r.get('members')==members and r.get('readonly_verified') is True for r in reports))
    if not valid:
        return dict(status='UNKNOWN',reason='MISSING_OR_CHANGED_RANK',expected_members=members,
                    observed_ranks=ranks,qualified=False)
    return dict(status='READONLY_COMPLETE',expected_members=members,
                ranks=sorted(reports,key=lambda r:r['rank']),qualified=False)
