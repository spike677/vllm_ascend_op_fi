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


def inventory(worker):
    modules=[];implementations={}
    for name,module in worker.model_runner.model.named_modules():
        cls=type(module);record=dict(path=name,type=cls.__module__+'.'+cls.__qualname__,attributes=[],objects={},registered_tensors={})
        for attribute in ('quant_method','impl','weight','weight_scale','q_norm','k_norm','qkv_proj','rotary_emb','attn'):
            value=registered_member(module,attribute)
            # Do not invoke descriptors or dereference raw tensor bytes.
            if value is not None:record['attributes'].append(attribute)
        for registry in ('_parameters','_buffers'):
            for attribute,value in vars(module).get(registry,{}).items():
                if value is not None:record['registered_tensors'][attribute]=dict(registry=registry,**tensor_metadata(value))
        for attribute in ('quant_method','impl'):
            value=registered_member(module,attribute)
            if value is not None:record['objects'][attribute]=class_name(value)
        for obj in (module,registered_member(module,'quant_method'),registered_member(module,'impl')):
            if obj is None:continue
            kind=type(obj);key=kind.__module__+'.'+kind.__qualname__
            try:
                path=inspect.getsourcefile(kind)
                if path and Path(path).is_file():implementations[key]=dict(file=path,sha256=sha(path))
            except (OSError,TypeError):pass
        modules.append(record)
    return dict(rank=worker.rank,model_class=type(worker.model_runner.model).__module__+'.'+type(worker.model_runner.model).__qualname__,
        modules=modules,implementations=implementations)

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
