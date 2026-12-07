"""Live attention survey. No C11/C12 binding until consumer joins are complete."""
import hashlib
import inspect
import pathlib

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
    def begin(self, phase):
        r = self.runtime
        current(r)
        require(phase == 'baseline' and r.owner is None and not r.in_step,
                'ATTENTION_SURVEY_BASELINE_ONLY')
        require(not r.audit()['recovery_required'], 'ATTENTION_RECOVERY_REQUIRED')
        require(all(getattr(r, name).observer is None for name in (
            'module_contracts','quant_contracts','parameter_contracts','logits_contracts',
            'vision_contracts','rope_contracts','sampling_contracts','collective_contracts','attention_contracts')),
            'ATTENTION_CAPTURE_BUSY')
        pairs = r.target_cache.get(NAME, [])
        require(pairs, 'ATTENTION_ACTUAL_TARGETS_REQUIRED')
        methods = []
        self.refs, self.sources = [], {}
        self.phase = phase
        self.role_sites = {'attention.full_attention_backend':[site for site,_ in pairs]}
        for site, module in pairs:
            impl = module.impl
            validate(r, impl)
            refs, sources = function_identity(module)
            self.refs.extend(refs)
            for name, kind in (('forward','writer'), ('forward_impl','compute')):
                original = original_method(r, impl, name)
                methods.append((site, impl, kind, original))
                actual = getattr(impl, name)
                self.refs.append((impl,name,getattr(actual,'__func__',actual),getattr(actual,'__self__',None)))
                target = original.__func__
                path = inspect.getsourcefile(target)
                require(path is not None, 'ATTENTION_SOURCE_REQUIRED')
                sources.append(dict(name=name,source_path=path,
                    source_sha256=hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()))
            self.sources[site] = sources
        o = AttentionObserver(r.model,r.runner,rank=r.rank,max_events=100000,max_bytes=128*1024*1024)
        o.configure(methods, (FIA,))
        self.observer = o
        return dict(rank=r.rank,phase=phase,sites=len(pairs),capture_id=o.capture_id,
                    binding_granted=False)

    def stop(self):
        require(not self.runtime.in_step, 'ATTENTION_STOP_DURING_STEP')
        self.check_current(bound=False)
        report = super().stop()
        report.update(schema='dcat.attention-contract-survey.v1',binding_granted=False)
        report['sha256'] = fingerprint({k:v for k,v in report.items() if k!='sha256'})
        return report


def review_fragment(report):
    require(report['sha256']==fingerprint({k:v for k,v in report.items() if k!='sha256'}), 'ATTENTION_REPORT_SHA')
    require(report['complete'] and not report['errors'] and report['phase']=='baseline', 'ATTENTION_CAPTURE_INCOMPLETE')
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
            require(frame['rows']['status']=='OBSERVED' and len(notices)==1 and len(notices[0])==1
                and set(notices[0])==set(frame['rows']['request_ids']), 'ATTENTION_ACTUAL_REQUEST_ROWS')
            ops = [e for e in events[begin['sequence']+1:end['sequence']]
                if e['kind']=='operator' and e.get('attention_boundary')==begin['call'] and e['schema']==FIA]
            require(len(ops)==1, 'ATTENTION_SINGLE_FIA_REQUIRED')
            proofs.append(fresh_prefill(begin,end,ops[0],next(iter(notices[0].values()))))
    require(not opened and {p['site'] for p in proofs}==set(report['roles']['attention.full_attention_backend']),
            'ATTENTION_ALL_TARGETS_REQUIRED')
    return dict(status='INPUT_OUTPUT_FRAGMENT_ONLY',calls=proofs,sha256=fingerprint(proofs),
                downstream_consumer_proven=False,binding_granted=False,qualification_granted=False)
