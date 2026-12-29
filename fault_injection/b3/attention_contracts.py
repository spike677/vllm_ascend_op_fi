"""Live attention observations; C12 binding requires the complete consumer join."""
import hashlib
import inspect
import pathlib
import torch

from .attention import validate
from .attention_contract_observer import AttentionObserver
from .attention_fia_contract import FIA, fresh_prefill
from .contract_dataflow import capture_events
from .environment import fingerprint
from .foundation_binding import current, require
from .module_contracts import ModuleContracts, function_identity

NAME = 'b3.row28.attention_denominator_proxy'


def original_method(runtime, obj, name):
    declared = inspect.getattr_static(type(obj), name)
    fn = getattr(obj, name)
    visited = set()
    for _ in range(8):
        if inspect.ismethod(fn) and fn.__self__ is obj and fn.__func__ is declared:
            return fn
        require(id(fn) not in visited and any(o is obj and n == name and f is fn
            for o,n,f in runtime.permanent_bindings), 'ATTENTION_FOREIGN_WRAPPER:' + name)
        visited.add(id(fn))
        fn = (getattr(fn, '__kwdefaults__', None) or {}).get('_original')
    raise ValueError('ATTENTION_WRAPPER_CHAIN_UNPROVEN')


class AttentionContracts(ModuleContracts):
    target_name=NAME
    def begin(self, phase):
        r = self.runtime
        current(r)
        require(phase in ('baseline','fault','restored') and not r.in_step
                and (r.owner is not None)==(phase=='fault'),'ATTENTION_OWNER_PHASE')
        self.recipe_name=r.recipe['name'] if phase=='fault' else None
        require(phase!='fault' or self.recipe_name==self.target_name,'ATTENTION_FAULT_RECIPE_REQUIRED')
        require(not r.audit()['recovery_required'], 'ATTENTION_RECOVERY_REQUIRED')
        require(all(getattr(getattr(r, name,None),'observer',None) is None for name in (
            'module_contracts','quant_contracts','parameter_contracts','logits_contracts',
            'vision_contracts','rope_contracts','sampling_contracts','collective_contracts','attention_contracts','alias_contracts','kv_backend_contracts')),
            'ATTENTION_CAPTURE_BUSY')
        pairs = r.target_cache.get(self.target_name, [])
        require(pairs, 'ATTENTION_ACTUAL_TARGETS_REQUIRED')
        methods = []
        self.refs, self.sources = [], {}
        self.layouts={}
        self.phase = phase
        self.active_sites=sorted(r.indices) if phase=='fault' else []
        require(phase!='fault' or self.active_sites==sorted(s for s,_ in pairs),'ATTENTION_FAULT_SCOPE')
        self.role_sites = {'attention.full_attention_backend':[site for site,_ in pairs]}
        for site, module in pairs:
            impl = module.impl
            validate(r, impl)
            self.layouts[site]={n:getattr(impl,n,None) for n in ('num_heads','num_kv_heads','head_size','scale')}
            refs, sources = function_identity(module)
            self.refs.extend(refs)
            for name, kind in (('forward','writer'), ('forward_impl','compute')):
                original = original_method(r, impl, name)
                methods.append((site, impl, kind, original))
                actual = getattr(impl, name)
                self.refs.append((impl,name,getattr(actual,'__func__',actual),getattr(actual,'__self__',None)))
                self.refs.append((type(impl),name,original.__func__,None))
                target = original.__func__
                path = inspect.getsourcefile(target)
                require(path is not None, 'ATTENTION_SOURCE_REQUIRED')
                sources.append(dict(name=name,source_path=path,
                    source_sha256=hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()))
            self.sources[site] = sources
        o = AttentionObserver(r.model,r.runner,rank=r.rank,max_events=100000,max_bytes=128*1024*1024)
        o.configure(methods, (FIA,))
        self.observer = o
        try:
            for site,module in pairs:
                def post(mod,args,output,site=site):
                    if not getattr(o.local,'depth',0):return
                    if not isinstance(output,torch.Tensor):
                        o.capture_error('ATTENTION_MODULE_RETURN_REQUIRED');return
                    extra=getattr(o,'alias_profile',None)
                    if extra is not None:extra.module_return(site,output)
                    o.append(dict(kind='module_output',frame=o.local.frame,site=site,
                        outputs=o.values(output),inputs=o.values(args),return_kind='tensor'))
                o.handles.append(module.register_forward_hook(post))
        except BaseException:
            o.remove();self.observer=None;raise
        return dict(rank=r.rank,phase=phase,sites=len(pairs),capture_id=o.capture_id,
                    binding_granted=False)

    def stop(self):
        require(not self.runtime.in_step, 'ATTENTION_STOP_DURING_STEP')
        self.check_current(bound=False)
        report = super().stop()
        report.update(schema='dcat.attention-contract-observation.v1',binding_granted=False,layouts=self.layouts,
            counts=None if self.phase!='fault' else {s:self.runtime.counts[i].detach().cpu().tolist() for s,i in self.runtime.indices.items()})
        report['sha256'] = fingerprint({k:v for k,v in report.items() if k!='sha256'})
        return report

    def check_current(self, *, bound=True):
        super().check_current(bound=bound)
        for site,layout in (self.bound_layouts if bound else self.layouts).items():
            impl=self.runtime.modules[site].impl
            require({n:getattr(impl,n,None) for n in layout}==layout,'ATTENTION_GEOMETRY_CHANGED')


def review_fragment(report):
    require(report['sha256']==fingerprint({k:v for k,v in report.items() if k!='sha256'}), 'ATTENTION_REPORT_SHA')
    require(report['complete'] and not report['errors'] and report['phase'] in ('baseline','fault','restored'), 'ATTENTION_CAPTURE_INCOMPLETE')
    events = capture_events(report['pages'])
    frames = {e['frame']:e for e in events if e['kind']=='frame_begin'}
    opened = {}
    proofs = []
    for end in events:
        if end['kind']=='attention_begin':
            require(end['call'] not in opened, 'ATTENTION_DUPLICATE_CALL')
            opened[end['call']] = end
        elif end['kind']=='attention_end':
            begin = opened.pop(end['call'], None)
            require(begin is not None, 'ATTENTION_RETURN_WITHOUT_CALL')
            if begin['boundary']!='compute' or begin['metadata']['num_actual_tokens']<=1:
                continue
            frame = frames[begin['frame']]
            notices = frame['scheduler_notices']
            rows=begin.get('rows',{})
            require(rows.get('status')=='OBSERVED' and len(notices)==1 and len(notices[0])==1
                and set(notices[0])==set(rows.get('request_ids',[]))
                and rows.get('request_to_row')=={rid:i for i,rid in enumerate(rows['request_ids'])},
                'ATTENTION_ACTUAL_REQUEST_ROWS')
            ops = [e for e in events[begin['sequence']+1:end['sequence']]
                if e['kind']=='operator' and e.get('attention_boundary')==begin['call'] and e['schema']==FIA]
            require(len(ops)==1, 'ATTENTION_SINGLE_FIA_REQUIRED')
            proofs.append(fresh_prefill(begin,end,ops[0],next(iter(notices[0].values()))))
    require(not opened and {p['site'] for p in proofs}==set(report['roles']['attention.full_attention_backend']),
            'ATTENTION_ALL_TARGETS_REQUIRED')
    return dict(status='INPUT_OUTPUT_FRAGMENT_ONLY',calls=proofs,sha256=fingerprint(proofs),
                downstream_consumer_proven=False,binding_granted=False,qualification_granted=False)
