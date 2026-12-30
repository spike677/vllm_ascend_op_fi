"""Qwen4 non-speculative GDN. Keep the real caller, kernel and downstream return."""
from collections import Counter
import hashlib
from pathlib import Path
import sys
import threading

import torch

from .bindings.interfaces import EDGES, review
from .quant_squeeze_join import local_spans
from .quant_squeeze_v2 import SqueezeV2, _hash, require
from .service_admission import location_identity
from .service_alias import decode_slots, private_window, confirm_shift, equal_bits
from .service_catalogue import ALIAS
from .service_qsa_input import observe_modules, _digest

from .service_profiles import REFERENCE_ALIAS as SITE

GDN = 'vllm_ascend.attention.gdn'
BUILDER = 'vllm_ascend.attention.gdn_attn_builder'
FLA = 'fla_npu.ops.ascendc'
STABLE = FLA+'._stable'
BASE = 'vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn'
PATCH = 'vllm_ascend.patch.worker.patch_qwen3_5'
MODEL = 'vllm.models.qwen4_exp.amd.model'
UPDATE = 'npu_causal_conv1d_update'
SOURCES = {
    BASE: 'ab382eb452adb1466f68d0e9e303f70b2b5248f77f3e73f211ea07e94dfd3c92',
    PATCH: 'e75c27695bc9c373059e6a3b5e10b334d9ed169fbd663668e97040388d374df0',
    MODEL: '4c4b686cf97d2c5256a2305602d8b585a9f9b60e3a7eac6e0b7d91b2b3fb737e',
    GDN: 'e9e31f8b5c4a39555571beb8460a3b5b50aeb9fb64cc7ab549cdbf2b8192ab40',
    BUILDER: '6fa5b6590ad4fe78142296756c2bdfe74b169a318aa909b87340e9c9bc9e7f56',
    FLA: '34c118823f64c5d44126863636e1e22b951b81f3c9bcfbc0b591e6db4a89761d',
    STABLE: 'b216b22ca2a646e8d7504457005b67d5b471c73b4bd9194c2699d6e25683bd7a',
}
LAUNCHER = '768f1218bdd97207926363eeb0ce2573e789f6aa4f62ddc806d72fb78d3fbf04'


def actual_entry(fn, fla, stable, *, executed):
    """The GDN import can retain the first-call wrapper after a module rebind."""
    direct = getattr(stable, UPDATE)
    require(direct.__globals__ is vars(stable) and direct.__code__.co_filename == stable.__file__
            and direct.__name__ == UPDATE, 'ALIAS_STABLE_CALLABLE')
    if fn is not direct:
        require(fn.__globals__ is vars(fla) and fn.__code__.co_filename == fla.__file__
                and fn.__code__.co_name == 'wrapper' and fn.__name__ == UPDATE,
                'ALIAS_GDN_REFERENCE')
        cells = {key: cell.cell_contents for key,cell in zip(fn.__code__.co_freevars,fn.__closure__)}
        bound = cells['bound']
        require(cells['name'] == UPDATE and (bound == [direct] or (not executed and bound == [])),
                'ALIAS_REBOUND')
    if executed:
        require(fla.BACKENDS.get(UPDATE) == 'stable' and stable._OP_CACHE.get(UPDATE) is not None,
                'ALIAS_BACKEND')


def library(stable):
    # The first decode may load the stable launcher. Discovery must not load it.
    raw = getattr(stable, '_loaded_path', None)
    require(raw is not None, 'ALIAS_LAUNCHER_NOT_LOADED')
    require(isinstance(raw, (str, Path)) and Path(raw).is_absolute(), 'ALIAS_LAUNCHER_PATH')
    path = Path(raw).resolve(strict=True)
    require(path.name == 'libfla_npu_stable.so' and path.is_file(), 'ALIAS_LAUNCHER')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    # The kernel dispatch is checked separately on the function actually invoked.
    stat = path.stat()
    with open('/proc/self/maps', encoding='utf-8') as maps:
        found = any(len(fields)==6 and fields[5]==str(path) and int(fields[4])==stat.st_ino
                    and fields[1]=='r-xp' for fields in (line.rstrip().split(None,5) for line in maps))
    require(found, 'ALIAS_NOT_MAPPED')
    return dict(path=str(path), sha256=digest, unverified=digest!=LAUNCHER)


def load_for_activation(config, boots):
    """Resolve the upstream lazy dispatcher only under a cold, boot-bound grant."""
    import json
    from .service_catalogue import ALIAS_NAME
    directory = config.directory()
    raw = (directory/'permit.json').read_bytes()
    doc = json.loads(raw)
    require('attention.alias_write_loss' in config.permit and doc['boots']==boots
            and doc['scope']=='isolated-development' and doc['expires'] is None
            and ALIAS_NAME not in doc['targets'] and (directory/'cold').read_text(encoding='ascii')
            == hashlib.sha256(raw).hexdigest(), 'ALIAS_BOOT_AUTHORITY')
    fla, stable, gdn = (sys.modules[n] for n in (FLA,STABLE,GDN))
    actual_entry(gdn.causal_conv1d_update,fla,stable,executed=False)
    require(fla._stable is stable and callable(fla._get_direct_op), 'ALIAS_RESOLVER')
    target = fla._get_direct_op(UPDATE)
    require(target is getattr(stable,UPDATE) and fla.BACKENDS.get(UPDATE)=='stable'
            and callable(stable._OP_CACHE.get(UPDATE)), 'ALIAS_BACKEND')
    return library(stable)


def layout(conv, ssm):
    require(conv.ndim==3 and conv.dtype==torch.bfloat16 and ssm.ndim==4 and ssm.dtype==torch.float32
            and conv.device==ssm.device and len(conv)==len(ssm)>1
            and conv.stride()[1:]==(conv.shape[2],1) and conv.stride(0)>=conv.shape[1]*conv.shape[2]
            and ssm.stride(0)>=ssm[0].numel() and ssm[0].is_contiguous(), 'ALIAS_STORAGE_LAYOUT')
    if conv.untyped_storage().data_ptr()==ssm.untyped_storage().data_ptr():
        page = conv.stride(0)*conv.element_size()
        require(page==ssm.stride(0)*ssm.element_size(), 'ALIAS_STATE_PAGE')
        delta = (ssm.data_ptr()-conv.data_ptr())%page
        require(conv[0].numel()*conv.element_size()<=delta and delta+
                ssm[0].numel()*ssm.element_size()<=page, 'ALIAS_OVERLAP')


def core_identity(runner, layer, gdn, loaded, *, site=SITE):
    # Qwen4 constructs the upstream Qwen class. The Ascend worker patch
    # installs its own functions on it without changing the Python type.
    upstream = loaded[BASE].QwenGatedDeltaNetAttention
    patch = loaded[PATCH]
    ascend = gdn.AscendGatedDeltaNetAttention
    require(loaded[MODEL].QwenGatedDeltaNetAttention is upstream and
            patch._GDN_PATCH_TARGET is upstream and
            patch.AscendGatedDeltaNetAttention is ascend and
            type(layer) is upstream, 'ALIAS_GDN_PROVIDER')
    require(layer.prefix==site and runner.compilation_config.static_forward_context.get(site) is layer,
            'ALIAS_GDN_CONTEXT')
    for name in ('forward', '_forward_core'):
        entry = getattr(layer,name)
        target = getattr(ascend,name)
        require(getattr(upstream,name) is target and getattr(entry,'__self__',None) is layer and
                getattr(entry,'__func__',None) is target and target.__globals__ is vars(gdn) and
                target.__code__.co_filename == gdn.__file__ and target.__name__ == name,
                'ALIAS_GDN_METHOD:'+name)
        review(entry, EDGES['AscendGatedDeltaNetAttention.'+name])
    return dict(layer=BASE+'.QwenGatedDeltaNetAttention', patch=PATCH,
                core=GDN+'.AscendGatedDeltaNetAttention._forward_core')


def select_gdn(runner, identity, *, site=None, evidence=None, verified_native=None):
    from .service_qsa_input import declared_path
    site=site or declared_path(ALIAS,SITE)
    layer = runner.model.get_submodule(site)
    loaded = sys.modules
    if evidence is None:
        require(verified_native is None,'ALIAS_SITE')
    audit=observe_modules(SOURCES,evidence,reader=_digest)
    gdn, fla, stable = loaded[GDN], loaded[FLA], loaded[STABLE]
    core = core_identity(runner,layer,gdn,loaded,site=site)
    actual_entry(gdn.causal_conv1d_update, fla, stable, executed=False)
    native = library(stable) if verified_native is None else verified_native
    conv,ssm = layer.kv_cache[:2]
    layout(conv,ssm)
    group = identity['tp']
    tp = len(group)
    index = group.index(identity['rank'])
    keys,values = layer.key_dim,layer.value_dim
    require(layer.tp_size==tp and keys%tp==values%tp==0 and
            conv.shape[1]==layer.conv_kernel_size-1 and conv.shape[2]==(2*keys+values)//tp
            and ssm.shape[1]*layer.head_v_dim==values//tp and
            tuple(ssm.shape[2:])==(layer.head_v_dim,layer.head_k_dim), 'ALIAS_SHARD')
    parts = [keys//tp,keys//tp,values//tp]
    own = dict(layout='gdn_qkv_columns', columns=[[index*d,(index+1)*d] for d in parts])
    method = Q4Alias.__name__
    facts = Q4Alias.operands(layer)
    dispatch = dict(reader=ALIAS.reader('q4'), native=dict(path=native['path']),
                    kernel_width=layer.conv_kernel_size, local=parts, core=core)
    dispatch.update(owner=site,interface='gdn.causal_update.1')
    audit=dict(audit,launcher=native)
    proof = location_identity(identity,site,method,own,dict(operands=facts,
                              role=ALIAS.version,dispatch=dispatch))
    return (dict(site=site,method=method,role=ALIAS.key,dispatch=dispatch,ownership=own,
                 witness=proof,replica=facts,**({'upstream':audit} if evidence is None else {})),layer,Q4Alias)

class Readback:
    """One adjacent decode frame per binding. Never credit a slot without an owner."""
    def __init__(self):
        self.last = {}
        self.counts = Counter(writes=0, changed=0, reads=0, retired=0)

    def retire(self):
        self.counts['retired'] += len(self.last)
        self.last.clear()

    def prove(self, owners, old, produced, *, fresh, sample):
        new, examples = {}, []
        reads = 0
        changed = []
        for i, owner in enumerate(owners):
            prior = self.last.get(owner.sequence)
            linked = bool(prior and owner.sequence not in fresh and owner.follows(prior[0]))
            if linked:
                before, written = prior[1:]
                require(equal_bits(before, old[i]), 'ALIAS_READBACK_DRIFT')
                # Only changed writes are retained. Never credit an equal or retired value.
                reads += 1
                if sample:
                    examples.append(dict(request_slot=owner.request_slot, slot=owner.cache_slot,
                                         from_position=prior[0].position, position=owner.position,
                                         original=_hash(before), private=_hash(written),
                                         consumed=_hash(old[i])))
            if not equal_bits(old[i], produced[i]):
                new[owner.sequence] = (owner,old[i],produced[i])
                changed.append(i)
        self.counts.update(writes=len(owners), changed=len(changed), reads=reads,
                           retired=len(self.last)-reads)
        self.last = new
        return reads, examples


class Q4Alias(SqueezeV2):
    """Redirect only this layer's decode writer. The recurrence and prefill remain native."""
    def __init__(self, runner, module, ops, spec, *, measure=False):
        self._init_schedule(runner,module,ops,spec,measure)
        from .service_qsa_input import declared_path
        self.site=declared_path(ALIAS,SITE)
        self.conv,self.ssm = module.kv_cache[:2]
        self.gdn = sys.modules[GDN]
        self.entry = self.gdn.causal_conv1d_update
        self.fla, self.stable = sys.modules[FLA], sys.modules[STABLE]
        self.chain = Readback()
        self.phases = Counter()
        self.fresh = set()
        self.inside = self.positions = None
        self.seen = self.updated = False

    @staticmethod
    def operands(layer):
        conv,ssm = layer.kv_cache[:2]
        # Mutable values are request-owned. Audit geometry here and each original slot at the writer.
        return dict(conv=list(conv.shape),ssm=list(ssm.shape),stride=list(conv.stride()),
                    conv_dtype=str(conv.dtype),ssm_dtype=str(ssm.dtype))

    def bound(self):
        return (self.runner.model.get_submodule(self.site) is self.module and
                self.module.kv_cache[0] is self.conv and self.module.kv_cache[1] is self.ssm)

    def attach(self):
        require(not self.pins and self.spec.role==ALIAS and self.spec.mode=='alias_lost_update'
                and self.spec.gain==1 and self.bound(),'ALIAS_BINDING')
        try:
            self._bind(self.runner,'execute_model',self.execute)
            self._bind(self.runner,'prepare_inputs',self.prepare)
            self._bind(self.module,'_forward_core',self.core)
            self._bind(self.gdn,'causal_conv1d_update',self.update)
        except Exception:
            self.detach()
            raise

    def detach(self):
        require(self.inside is None and self.positions is None,'ALIAS_IN_FLIGHT')
        super().detach()
        self.chain.retire()
        self.fresh.clear()

    def report(self):
        return dict(super().report(),role=ALIAS.key,reader=ALIAS.reader('q4'),
                    phases=dict(self.phases),readback=dict(self.chain.counts),
                    awaiting_read=len(self.chain.last))

    def failure(self, exc):
        code = str(exc) if str(exc).startswith(('ALIAS_','D032_')) else type(exc).__name__
        self.first_failure = self.first_failure or code[:160]
        self.stats.record('FAILED',error=code[:160])
        self.chain.retire()

    def execute(self, base, scheduler_output, *args, **kwargs):
        def run(*a,**kw):
            self.seen = self.updated = False
            try:
                self.fresh = set(scheduler_output.finished_req_ids)
                self.fresh.update(r.req_id for r in scheduler_output.scheduled_new_reqs)
            except (TypeError,AttributeError):
                self.failure(ValueError('ALIAS_UNKNOWN_GENERATION'))
                self.fresh = set()
            try:
                result = base(*a,**kw)
                if not self.updated:
                    self.chain.retire()
                return result
            finally:
                self.positions = None
                self.fresh.clear()
        return super().execute(run,scheduler_output,*args,**kwargs)

    def prepare(self,base,scheduler_output,*args,**kwargs):
        batch = super().prepare(base,scheduler_output,*args,**kwargs)
        if self.frame is not None and self.thread==threading.get_ident():
            self.positions = getattr(batch,'positions',None)
        return batch

    def core(self,base,*args,**kwargs):
        if self.thread!=threading.get_ident() or self.frame is None:
            return base(*args,**kwargs)
        if self.first_failure:
            return base(*args,**kwargs)
        try:
            require(not self.seen and self.bound(),'ALIAS_CORE_REENTRY')
            self.seen = True
            meta = self.gdn.get_forward_context().attn_metadata[self.module.prefix]
            require(meta.num_spec_decodes==0,'ALIAS_SPEC')
            if meta.num_decodes:
                self.inside = meta
            else:
                require(meta.num_prefills>0,'ALIAS_NO_PHASE')
        except Exception as exc:
            self.failure(exc)
            return base(*args,**kwargs)
        try:
            result = base(*args,**kwargs)
            if not meta.num_decodes:
                self.phases['prefill_only'] += 1
                # There is no eligible update or consumer in a prefill-only step.
                self.frame = None
            elif not self.updated:
                self.failure(ValueError('ALIAS_DECODE_BYPASS'))
            return result
        finally:
            self.inside = None

    def update(self,base,x,state,*args,**kwargs):
        meta = self.inside
        if meta is None or self.thread!=threading.get_ident():
            return base(x,state,*args,**kwargs)
        try:
            require(not self.updated,'ALIAS_REPEAT')
            self.updated = True
            from .bindings.guards import original
            entry = original(base)
            require(not self.first_failure and entry is self.entry and state is self.conv
                    and self.ops.get_npu_format(state)==2,'ALIAS_LIVE_STATE')
            actual_entry(entry,self.fla,self.stable,executed=False)
            rows,schedule = self.frame
            spans = local_spans(rows,schedule,meta.num_actual_tokens)
            owners = decode_slots(rows,spans,meta,self.positions,state,x,kwargs)
            if getattr(self,'live_pages',None) is not None:
                blocks,ratio=self.live_pages
                require(ratio==1 and all(o.cache_slot in blocks for o in owners),'CACHE_SLAB_GDN_DRIFT')
            old,scratch = private_window(state,owners,budget=64<<20)
            require(self.ops.get_npu_format(scratch)==2,'ALIAS_PRIVATE_FORMAT')
        except Exception as exc:
            self.failure(exc)
            return base(x,state,*args,**kwargs)
        # The real update runs once. An operator exception cannot safely be replayed.
        result = base(x,scratch,*args,**kwargs)
        try:
            require(result is kwargs['out'],'ALIAS_CALLER_OUTPUT')
            actual_entry(entry,self.fla,self.stable,executed=True)
            produced = confirm_shift(state,scratch,owners,old,x)
            n = len(owners)
            key = (str(n) if n<=8 else '9+')+'-single'
            sample = self.measure and key not in self.examples
            reads, evidence = self.chain.prove(owners,old,produced,fresh=self.fresh,sample=sample)
            if evidence:
                self.examples[key] = dict(step=self.steps,reads=evidence[:8],output=_hash(result))
            self.phases['mixed' if meta.num_prefills else 'decode'] += 1
            self.trace.update(repr([(o.sequence,o.position) for o in owners]).encode())
            self.batches[key] += 1
            self.completed += n
            self.stats.record('CHANGED' if reads else 'AWAITING_READBACK')
        except Exception as exc:
            self.failure(exc)
        return result
