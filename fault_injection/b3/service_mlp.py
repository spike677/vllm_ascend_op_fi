"""Bind partial MLP loss to the actual residual reader, once per scheduled step."""
import sys

import torch

from .quant_squeeze_v1 import SqueezeV1
from .quant_squeeze_v2 import SqueezeV2, _hash, require
from .service_admission import identify, location_identity, runner_api
from .service_catalogue import MLP
from .service_expert_ops import mlp_rows
from .service_prepared_text import TextOperand
from .service_profiles import Q4, V41
from .service_qsa_input import observe_modules, _digest
from .service_text import COMMON, UPSTREAM, _method
from .service_v41_text import MODEL, SOURCES, first_decoder


AMD = 'vllm.models.qwen4_exp.amd.model'
HC = 'vllm_ascend.models.qwen4_exp.hc_fused'
Q4_SOURCES = {
    AMD: '4c4b686cf97d2c5256a2305602d8b585a9f9b60e3a7eac6e0b7d91b2b3fb737e',
    HC: 'ab26d8f3c0a3bdc68358ff683c7a84f090320118698324e259f8bf0322487c24',
    UPSTREAM: COMMON[UPSTREAM],
}


def owners(runner, model, *, index=None):
    if model == 'v41':
        path, layer = first_decoder(runner)
        return path+'.mlp', layer, layer
    from .service_layer_roles import rules
    cfg=rules()[1]['q4']
    layers=runner.model.get_submodule(cfg['root'])
    role=cfg['roles'][MLP.key]
    if index is None:
        # A point binding consumes the next decoder's HC input. Preserve the
        # reviewed production site whenever it has a real successor.
        require(len(layers)>=2,'MLP_Q4_FOLLOWING')
        from .service_model_manifest import service
        selection=service()
        preferred=Q4.layer
        if selection is not None:
            from .bindings.adapters import points
            doc=selection.release.native_document
            paths=points(doc,MLP)
            require(paths,'MLP_ROLE_PATH')
            eligible=[int(p[len(cfg['root'])+1:].split('.')[0]) for p in paths]
            # Prefer the attention span when it has a live next-layer reader.
            attention=set(f['layers'][0]
                          for f in doc['projection']['families'] if f['role']=='qkv' and f['layers'])
            preferred=next((i for i in eligible if i in attention and i+1<len(layers)),
                           next((i for i in eligible if i+1<len(layers)),eligible[-1]))
        index=preferred if selection is not None else min(preferred,len(layers)-2)
    layer=layers[index]
    require(layer.layer_idx==index,'MLP_LAYER')
    if index+1<len(layers):
        following=layers[index+1]
        require(following.layer_idx==index+1 and following.use_hc_sequence_parallel is False,
                'MLP_Q4_FOLLOWING')
        reader=getattr(following,role['reader'])
    else:
        parent=runner.model.get_submodule(cfg['root'].rsplit('.',1)[0])
        reader=getattr(parent,role['terminal'])
    return f"{cfg['root']}.{index}.{role['path']}",layer,reader


def hc_channels(reader, q4, width):
    count = reader.hc_count if q4 else reader.hc_mult
    require(type(count) is int and count>0 and (not q4 or reader.hyper_hidden_size == count*width),
            'MLP_HC_CHANNELS')
    return count


def mlp_candidate(runner, identity, *, index=None, evidence=None, named=None):
    model, api = identify(runner), runner_api(runner)
    require((model is Q4 and api=='v2') or (model is V41 and api in ('v1','v2')), 'MLP_RUNNER')
    q4 = model is Q4
    adapter = Q4MLP if q4 else V41MLP
    require(index is None or (q4 and evidence is not None and named is not None),'MLP_SCOPE')
    site, layer, reader = owners(runner, adapter.model,index=index)
    target = layer.mlp
    aliases=([n for n,m in runner.model.named_modules(remove_duplicate=False) if m is target]
             if named is None else named.get(id(target)))
    require(aliases == [site]
            and runner.model.get_submodule(site) is target, 'MLP_ALIAS')
    sources = Q4_SOURCES if q4 else {MODEL: SOURCES[MODEL]}
    audit = observe_modules(sources,evidence,reader=_digest)
    if q4:
        amd = sys.modules[AMD]
        require(type(layer) is amd.Qwen4ExpDecoderLayer and type(target) is amd.Qwen4ExpSparseMoeBlock
                and type(reader) is sys.modules[HC].AscendTextGatedResidual, 'MLP_Q4_OWNER')
        _method(target, 'forward', sys.modules[UPSTREAM].Qwen3NextSparseMoeBlock.forward)
        readers = ('combine', 'combine_and_mix')
    else:
        deployment = sys.modules[MODEL]
        require(isinstance(layer, deployment.DeepseekV41DecoderLayer) and
                type(target) is deployment.DeepseekV41MoE, 'MLP_V41_OWNER')
        _method(target, 'forward', deployment.DeepseekV41MoE.forward)
        readers = ('hc_post',)
    _method(layer, 'forward', (amd.Qwen4ExpDecoderLayer if q4 else deployment.DeepseekV41DecoderLayer).forward)
    for name in readers:
        _method(reader, name, getattr(sys.modules[HC].AscendTextGatedResidual if q4
                                      else deployment.DeepseekV41DecoderLayer,name))
    require(unsharded(layer,q4), 'MLP_TOKEN_SHARD')
    width = runner.vllm_config.model_config.hf_text_config.hidden_size
    tp = identity['tp']
    require(identity['rank'] in tp and len(set(tp)) == len(tp) ==
            runner.vllm_config.parallel_config.tensor_parallel_size and
            target.gate.weight.ndim == 2 and target.gate.weight.shape[-1] == width, 'MLP_TP')
    scope = dict(layout='replicated_hidden', width=width, channels=hc_channels(reader,q4,width))
    plan = dict(sources=sorted(sources), consumer=MLP.reader(adapter.model), readers=list(readers),
                producer=type(target).__name__, layer=layer.layer_idx, sequence_parallel=False)
    if index is not None:
        plan.pop('sources')
        labels=named.get(id(reader))
        require(labels and len(labels)==1,'MLP_READER_ALIAS')
        plan.update(reader_path=labels[0])
    replica = adapter.operands(target)
    proof = location_identity(identity,site,adapter.__name__,scope,
                              dict(operands=replica,role=MLP.version,dispatch=plan))
    return (dict(site=site,method=adapter.__name__,role=MLP.key,dispatch=plan,
                 ownership=scope,witness=proof,replica=replica,
                 **({'upstream':audit} if evidence is None else {})),target,adapter)


def unsharded(layer,q4):
    return (layer.use_sequence_parallel is False and layer.mlp.is_sequence_parallel is False
            and (not q4 or layer.use_hc_sequence_parallel is False))


class MLPOperand(TextOperand):
    def __init__(self, live):
        super().__init__(live)
        self.model = live.model
        self.positions = None

    def failure(self, exc):
        if not self.refused:
            self.refused = True
            code = str(exc)[:160] if str(exc).startswith(('MLP_', 'D032_')) else type(exc).__name__
            self.live.first_failure = self.live.first_failure or code
            self.live.stats.record('FAILED', error=code)
        self.live.pending = None

    def decoder(self, base, *args, **kwargs):
        if not self.in_step():
            return base(*args, **kwargs)
        idx = 3 if self.model == 'q4' else 0
        self.positions = args[idx] if len(args)>idx else kwargs.get('positions')
        try:
            return base(*args, **kwargs)
        finally:
            self.positions = None

    def producer(self, base, *args, **kwargs):
        values = base(*args, **kwargs)
        if self.in_step() and not self.refused:
            if self.live.pending is not None or self.positions is None:
                self.failure(ValueError('MLP_PRODUCER_CONTEXT'))
            else:
                self.live.pending = values, self.positions
        return values

    def reader(self, base, *args, **kwargs):
        live = self.live
        # V4.1 attention uses this reader before the FFN. Q4 combine_and_mix
        # may call combine internally. Neither should count as a second read.
        if not self.in_step() or live.pending is None:
            return base(*args, **kwargs)
        values, positions = live.pending
        live.pending = None
        idx = int(self.model == 'q4')
        try:
            require(live.bound() and len(args)>idx and args[idx] is values and
                    values.ndim == 2 and values.shape[1] == live.width, 'MLP_READER')
            # HC receives one MLP stream but returns the entire residual bundle.
            # TextGR flattens C*H. V4.1 retains the explicit channel axis.
            residual = args[1-idx]
            channels = hc_channels(live.reader, bool(idx), live.width)
            layout = ((len(values),channels*live.width) if idx else
                      (len(values),channels,live.width))
            require(isinstance(residual,torch.Tensor) and residual.shape==layout and
                    residual.device==values.device and residual.dtype==values.dtype,
                    'MLP_HC_INPUT_LAYOUT')
            info = self.frame(len(values))
            operand, metrics = mlp_rows(values, positions, info[0], live.spec, sample=info[-1])
            if info[-1]:
                source = _hash(values)
                metrics.update(reference=source, operand=_hash(operand), branch=base.__name__,
                               reader=MLP.reader(self.model), channels=channels, width=live.width,
                               residual_shape=list(layout), residual=_hash(residual))
            else:
                source = None
        except Exception as exc:
            self.failure(exc)
            return base(*args, **kwargs)
        result = base(*args[:idx], operand, *args[idx+1:], **kwargs)
        try:
            out = result[0] if isinstance(result,tuple) else result
            require(isinstance(out, torch.Tensor) and out.shape==layout and
                    out.dtype==residual.dtype and out.device==residual.device, 'MLP_HC_LAYOUT')
            if info[-1]:
                metrics['output_shape'] = list(out.shape)
                require(_hash(residual)==metrics['residual'] and _hash(values) == source and
                        _hash(operand) == metrics['operand'],
                        'MLP_HC_WRITEBACK')
            self.record_read(info,len(values),out,metrics,source)
        except Exception as exc:
            self.failure(exc)
        return result


class MLPBinding:
    def __init__(self,runner,module,ops,spec,*,measure=False,index=None):
        self._init_schedule(runner,module,ops,spec,measure)
        self.index=index
        self.site, self.layer, self.reader = owners(runner,self.model,index=index)
        self.gate = module.gate.weight
        self.width = runner.vllm_config.model_config.hf_text_config.hidden_size
        self.path = MLPOperand(self)
        require(self.bound(), 'MLP_REBOUND')

    @staticmethod
    def operands(module):
        # No parameters are modified. Keep the replicated gate as an identity witness.
        weight = module.gate.weight
        return dict(shape=list(weight.shape),dtype=str(weight.dtype),sha256=_hash(weight))

    def bound(self):
        _, layer, reader = owners(self.runner,self.model,index=self.index)
        return (layer is self.layer and layer.mlp is self.module and reader is self.reader and
                self.module.gate.weight is self.gate and unsharded(layer,self.model == 'q4'))

    def attach(self):
        require(not self.pins and not self.steps, 'D032_ALREADY_ATTACHED')
        try:
            self._bind(self.runner,'execute_model',self.execute)
            self._bind(self.runner,'prepare_inputs' if self.model=='q4' else '_prepare_inputs',self.prepare)
            self._bind(self.layer,'forward',self.path.decoder)
            self._bind(self.module,'forward',self.path.producer)
            for name in (('combine','combine_and_mix') if self.model=='q4' else ('hc_post',)):
                self._bind(self.reader,name,self.path.reader)
        except Exception:
            self.detach()
            raise

    def report(self):
        return dict(super().report(), role=MLP.key, reader=MLP.reader(self.model))

    def execute(self,base,scheduler_output,*args,**kwargs):
        self.path.refused = False

        def forward(*a,**kw):
            result = base(*a,**kw)
            if self.pending is not None:
                self.path.failure(ValueError('MLP_NOT_CONSUMED'))
            return result
        return super().execute(forward,scheduler_output,*args,**kwargs)


class Q4MLP(MLPBinding, SqueezeV2):
    model = 'q4'


class V41MLP(MLPBinding, SqueezeV1):
    model = 'v41'
