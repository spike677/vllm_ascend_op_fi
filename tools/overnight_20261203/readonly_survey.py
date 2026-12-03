"""Read-only model/source/Native survey. Never binds authority or installs sites."""
import hashlib,inspect,json,os,subprocess,sys
from pathlib import Path

SYMBOLS={'hccl_observe':['HcclAllReduce'],'postwrite':['dcat_pw_open_stream_v2','dcat_pw_copy_region_v2'],
    'hccl_quant':['blue_hccl_arm','blue_hccl_disarm','blue_hccl_state','blue_hccl_copy_quantized']}

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def native_probe(path,expected,symbols):
    """Only trusted SHA-pinned library paths; dlopen in a short-lived subprocess."""
    p=Path(path)
    if not p.is_file() or p.is_symlink() or sha(p)!=expected:
        return dict(status='NEEDS_ADAPTATION',reason='NATIVE_FILE_SHA_MISMATCH_OR_MISSING',path=str(p))
    program="import ctypes,json,sys;lib=ctypes.CDLL(sys.argv[1]);names=json.loads(sys.argv[2]);print('DCAT_NATIVE_SYMBOLS='+json.dumps({n:hasattr(lib,n) for n in names}),flush=True)"
    try:
        result=subprocess.run([sys.executable,'-c',program,str(p.resolve()),json.dumps(symbols)],capture_output=True,timeout=45)
        lines=[line.removeprefix(b'DCAT_NATIVE_SYMBOLS=') for line in result.stdout.splitlines() if line.startswith(b'DCAT_NATIVE_SYMBOLS=')]
        found=json.loads(lines[0]) if result.returncode==0 and len(lines)==1 else {}
        passed=result.returncode==0 and all(found.get(n) is True for n in symbols)
        return dict(status='DIRECTLY_APPLICABLE' if passed else 'NEEDS_ADAPTATION',path=str(p),sha256=expected,
            exit_code=result.returncode,symbols=found,stderr=result.stderr.decode(errors='replace')[-2000:],calls_executed=False)
    except subprocess.TimeoutExpired:return dict(status='NEEDS_ADAPTATION',reason='NATIVE_DLOPEN_TIMEOUT',path=str(p))

def registered_member(obj,name):
    """Read Module registries without calling descriptors or custom __getattr__."""
    values=vars(obj)
    for registry in ('_modules','_parameters','_buffers'):
        entries=values.get(registry,{})
        if isinstance(entries,dict) and name in entries:return entries[name]
    value=inspect.getattr_static(obj,name,None)
    if isinstance(value,property) or inspect.isdatadescriptor(value):return None
    return value


def class_name(obj):return type(obj).__module__+'.'+type(obj).__qualname__


def tensor_metadata(value):
    """Only exact Tensor/Parameter metadata; no storage, CPU copy or data hash."""
    torch=sys.modules.get('torch')
    if torch is None or type(value) not in (torch.Tensor,torch.nn.Parameter):
        return dict(type=class_name(value),metadata_status='UNREVIEWED_TENSOR_TYPE')
    return dict(type=class_name(value),shape=list(value.shape),dtype=str(value.dtype),
                device=str(value.device),requires_grad=value.requires_grad,
                metadata_status='METADATA_ONLY',tensor_bytes_read=False)


def static_flags(obj, names):
    result={};missing=object()
    for name in names:
        raw=inspect.getattr_static(obj,name,missing)
        if raw is missing:
            result[name]=dict(present=False)
        elif isinstance(raw,property) or inspect.isdatadescriptor(raw):
            result[name]=dict(present=True,type=class_name(raw),value_unread=True)
        elif type(raw) in (bool,int,float,str) or raw is None:
            result[name]=dict(value=raw,present=True)
        else:result[name]=dict(present=True,type=class_name(raw),value_unread=True)
    return result


def dispatch_metadata(obj):
    """Record the stored dispatch callable without executing it or descriptors."""
    methods={}
    for name in ('forward','_forward_method','forward_oot','forward_native','_forward_conv'):
        raw=inspect.getattr_static(obj,name,None)
        entry=dict(present=raw is not None,stored_on_instance=name in vars(obj),type=class_name(raw))
        if inspect.ismethod(raw):
            fn=raw.__func__;entry['bound_to_this_object']=raw.__self__ is obj
        elif inspect.isfunction(raw):
            fn=raw;entry['bound_to_this_object']=None
        else:
            entry['callable_unread']=True;methods[name]=entry;continue
        entry.update(module=fn.__module__,qualname=fn.__qualname__,signature=str(inspect.signature(fn)),
                     wrapped_attribute_present='__wrapped__' in vars(fn))
        entry['class_function_matches']={
            candidate:inspect.getattr_static(type(obj),candidate,None) is fn
            for candidate in ('forward','forward_oot','forward_native','_forward_conv')}
        path=inspect.getsourcefile(fn)
        if path and Path(path).is_file():entry.update(file=path,sha256=sha(path))
        methods[name]=entry
    return dict(class_name=class_name(obj),mro=[c.__module__+'.'+c.__qualname__ for c in type(obj).__mro__],
                flags=static_flags(obj,('enable_linear','_enforce_enable')),
                methods=methods,methods_executed=False)


def group_metadata(group):
    if group is None:return dict(present=False)
    result=dict(present=True,type=class_name(group),collectives_executed=False,
                flags=static_flags(group,('rank_in_group','world_size','rank')))
    ranks=inspect.getattr_static(group,'ranks',None)
    result['members']=list(ranks) if type(ranks) in (list,tuple) and all(type(r) is int for r in ranks) else None
    return result


def moe_metadata(obj, named_modules):
    """Record plain attributes/registries; never evaluate router properties."""
    result=dict(type=class_name(obj),flags=static_flags(obj,('is_sequence_parallel',
        'is_internal_router','top_k','use_grouped_topk','topk_group','num_expert_group',
        'renormalize','scoring_func')),methods_executed=False)
    result['property_sources']={}
    for name in ('gate','is_internal_router'):
        raw=inspect.getattr_static(type(obj),name,None)
        if isinstance(raw,property) and inspect.isfunction(raw.fget):
            fn=raw.fget;path=inspect.getsourcefile(fn)
            entry=dict(module=fn.__module__,qualname=fn.__qualname__,
                       wrapped_attribute_present='__wrapped__' in vars(fn),getter_executed=False)
            if path and Path(path).is_file():entry.update(file=path,sha256=sha(path))
            result['property_sources'][name]=entry
    gate=registered_member(obj,'_gate')
    if gate is not None:
        result['stored_gate']=dict(type=class_name(gate),
            observed_module_paths=sorted(p for p,m in named_modules.items() if m is gate))
        missing=object();cached=inspect.getattr_static(gate,'weight_fp32',missing)
        for registry in ('_parameters','_buffers','_modules'):
            values=vars(gate).get(registry,{})
            if isinstance(values,dict) and 'weight_fp32' in values:
                cached=values['weight_fp32'];break
        if cached is missing:metadata=dict(present=False)
        elif isinstance(cached,property) or inspect.isdatadescriptor(cached):
            metadata=dict(present=True,value_unread=True,type=class_name(cached))
        else:metadata=dict(present=True,**tensor_metadata(cached))
        result['stored_gate']['weight_fp32']=metadata
    config=registered_member(obj,'moe_config')
    if config is not None:
        result['moe_config']=static_flags(config,('tp_size','ep_size','dp_size','num_experts','num_local_experts'))
        result['config_groups']={name:group_metadata(registered_member(config,name))
                                 for name in ('tp_group','ep_group','dp_group')}
    return result


def runtime_metadata(worker):
    runner=worker.model_runner
    result=dict(runner_class=class_name(runner),
        runner_flags=static_flags(runner,('use_async_scheduling','speculative_config','supports_mm_inputs',
            'uses_mrope','enable_prompt_embeds','use_mla')),
        sources={})
    vllm_config=registered_member(runner,'vllm_config')
    parallel=registered_member(vllm_config,'parallel_config') if vllm_config is not None else None
    if parallel is not None:
        result['parallel_flags']=static_flags(parallel,('tensor_parallel_size','pipeline_parallel_size',
            'data_parallel_size','enable_expert_parallel'))
    parallel_module=sys.modules.get('vllm.distributed.parallel_state')
    if parallel_module is not None:
        result['groups']={name:group_metadata(vars(parallel_module).get(name)) for name in ('_TP','_EP','_DP','_PP')}
    # Loaded source bytes only: do not import a plugin or call model methods.
    for name in ('vllm.model_executor.models.deepseek_v2','vllm_ascend.ops.rotary_embedding',
                 'vllm_ascend.attention.mla_v1','vllm_ascend.worker.model_runner_v1'):
        module=sys.modules.get(name)
        path=vars(module).get('__file__') if module is not None else None
        if type(path) is str and Path(path).is_file():
            result['sources'][name]=dict(file=path,sha256=sha(path))
    return result


def inventory(worker):
    modules=[];implementations={}
    named_modules=dict(worker.model_runner.model.named_modules())
    for name,module in named_modules.items():
        cls=type(module);record=dict(path=name,type=cls.__module__+'.'+cls.__qualname__,attributes=[],objects={},registered_tensors={})
        if name=='visual.patch_embed.proj':record['dispatch']=dispatch_metadata(module)
        if record['type'] in ('vllm.model_executor.models.deepseek_v2.DeepseekV2MoE',
                             'vllm_ascend.ops.fused_moe.fused_moe.AscendMoERunner'):
            record['moe_runtime']=moe_metadata(module,named_modules)
        for attribute in ('quant_method','impl','weight','weight_scale','q_norm','k_norm','qkv_proj','rotary_emb','attn'):
            value=registered_member(module,attribute)
            # Do not invoke descriptors or dereference raw tensor bytes.
            if value is not None:record['attributes'].append(attribute)
        for registry in ('_parameters','_buffers'):
            for attribute,value in vars(module).get(registry,{}).items():
                if value is not None:record['registered_tensors'][attribute]=dict(registry=registry,**tensor_metadata(value))
        for attribute in ('quant_method','impl'):
            value=registered_member(module,attribute)
            if value is not None:
                record['objects'][attribute]=class_name(value)
                if attribute=='impl':
                    record['implementation_flags']=static_flags(value,('use_mla_rope','fa_quant_layer','speculative_config'))
        for obj in (module,registered_member(module,'quant_method'),registered_member(module,'impl')):
            if obj is None:continue
            kind=type(obj);key=kind.__module__+'.'+kind.__qualname__
            try:
                path=inspect.getsourcefile(kind)
                if path and Path(path).is_file():implementations[key]=dict(file=path,sha256=sha(path))
            except (OSError,TypeError):pass
        modules.append(record)
    return dict(rank=worker.rank,model_class=type(worker.model_runner.model).__module__+'.'+type(worker.model_runner.model).__qualname__,
        modules=modules,implementations=implementations,runtime=runtime_metadata(worker))

def survey(worker,document,native_paths):
    from demoncat.runtime.vllm_ascend.worker_extension.environment_admission import assess_technical
    from demoncat.runtime.vllm_ascend.worker_extension.deployment_acceptance import observe_deployment
    actual=observe_deployment(worker,worker.model_runner.model)
    actual['cann']=actual['cann'][0] if len(actual.get('cann',[]))==1 else None
    observed=inventory(worker);names={r['path'] for r in observed['modules']};items=[]
    probes={role:native_probe(path,document['native_sha256'][role],SYMBOLS.get(role,[])) for role,path in native_paths.items() if role in SYMBOLS}
    for record in document['records']:
        name=record['l3']['mechanism'];spec=document['technical_review'][name]
        technical=assess_technical(worker,name,spec,actual,native_paths,document['native_sha256'])
        reasons=list(technical['reasons'])
        for role in spec['native_roles']:
            if role not in probes or probes[role]['status']!='DIRECTLY_APPLICABLE':reasons.append('NATIVE_DLOPEN_OR_SYMBOL_UNPROVEN:'+role)
        missing=[r['module_path'] for r in spec['targets'] if r['root']=='model' and r['module_path'] not in names]
        status='DIRECTLY_APPLICABLE' if not reasons else 'NEEDS_ADAPTATION'
        if missing and all(p.startswith('visual.') for p in missing) and not any(p.startswith('visual.') for p in names):status='NOT_APPLICABLE_CURRENT_PROFILE'
        items.append(dict(mechanism=name,status=status,reasons=sorted(set(reasons)),missing_targets=missing,
            technical=technical,reference_resolved_targets=record['l3']['resolved_targets'],qualification_granted=False))
    return dict(schema='dcat.readonly.adaptation.v1',rank=worker.rank,identity=actual,inventory=observed,native=probes,items=items,
        authority_installed=False,permits_installed=False,injection_performed=False,model_tensors_read=False,
        note='Static technical applicability only. Consumer, effect, restoration and new-combination qualification require later tests.')

class ReadonlySurveyExtension:
    def dcat_readonly_survey(self):
        # Fixed deployment paths only; RPC has no import/path/authority arguments.
        if os.environ.get('DCAT_NIGHT_READONLY')!='1':return dict(rank=self.rank,status='REFUSED',reason='DEDICATED_READONLY_DEPLOYMENT_REQUIRED')
        document=json.loads(Path('/release/registration/formal-registry.json').read_bytes())
        paths={k:'/release/native/'+v for k,v in dict(postwrite='libdcat_postwrite.so',hccl_quant='libblue_hccl_quant.so',hccl_observe='libhccl_observe.so').items()}
        try:return survey(self,document,paths)
        except Exception as error:return dict(rank=self.rank,status='REFUSED',reason=type(error).__name__+':'+str(error))
