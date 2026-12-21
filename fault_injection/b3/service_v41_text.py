"""V4.1 decoder input RMSNorm and the actual DSA reader in the V1 runner."""
import inspect
import sys

import torch

from .quant import same
from .quant_squeeze_v1 import SqueezeV1
from .quant_squeeze_v2 import _hash, require
from .service_admission import location_identity
from .service_catalogue import NORM
from .service_prepared_text import TextOperand
from .service_qsa_input import _digest

MODEL='vllm_ascend.models.deepseek_v41.model'
DSA='vllm_ascend.attention.dsa_v41'
LAYER='vllm_ascend.ops.layernorm'
CUSTOM='vllm.model_executor.custom_op'
SOURCES={
    MODEL:'3575e46a01ab20d839aa7ac1272307dde89802a7e722b7dd55b35e8d2dad03b1',
    DSA:'9ac07cd6f9643efb032c414df6a06fdd8763942e6a73f44907101a303fd17579',
    LAYER:'ca11570d3bfcb659b4aa9e337f199d26851bf0a5baf3a9a79d642f7e3dc15b6b',
    CUSTOM:'caaa422b914d74a58c3d7a1653af76e2834f41cc2d4fbe65d10d4ad50dbb4d38',
}


def first_decoder(runner):
    # The small fixture and the full model can have different wrapper prefixes.
    options=[(n,m) for n,m in runner.model.named_modules(remove_duplicate=False)
             if n=='layers.0' or n.endswith('.layers.0')]
    require(len(options)==1, 'TEXT_V41_DECODER_COUNT')
    path,layer=options[0]
    require(layer.layer_idx==0 and runner.model.get_submodule(path) is layer,
            'TEXT_V41_DECODER')
    return path, layer


def decoder_heads(runner,layer,identity):
    tp=identity['tp']
    cfg=runner.vllm_config.model_config.hf_text_config
    size=len(tp)
    require(size==runner.vllm_config.parallel_config.tensor_parallel_size and
            identity['rank'] in tp and len(set(tp))==size and cfg.num_attention_heads>0
            and cfg.num_attention_heads%size==0 and layer.hidden_size==cfg.hidden_size and
            layer.self_attn.n_local_heads==cfg.num_attention_heads//size, 'TEXT_V41_SHARD')
    local=layer.self_attn.n_local_heads
    start=tp.index(identity['rank'])*local
    return dict(layout='replicated_hidden',width=cfg.hidden_size,reader_heads=[start,start+local])


def projection_reader(impl):
    """Bind the post-projection reader once. This grants no Runner or write capability."""
    def accepts(fn,fields):
        try:
            call=inspect.signature(fn).bind(*([None]*len(fields)))
        except (TypeError,ValueError):
            return False
        return not inspect.iscoroutinefunction(fn) and tuple(call.arguments)==fields

    index=('attn','hidden_states','qr','cos','sin')
    require(accepts(impl._prepare_inputs_and_caches,('attn','hidden_states','metadata','metadata_by_prefix')),
            'TEXT_V41_PROJECTION_CALL')
    for layout,inputs,tail in (
            ('query_qr_index',('query_hidden','cache_hidden','query_metadata','cache_metadata'),('metadata',)),
            ('query_index',('hidden_states','local_metadata','global_metadata'),())):
        if accepts(impl._preprocess,('attn',*inputs)) and accepts(impl._prepare_indexer_inputs,index+tail):
            return layout
    raise ValueError('TEXT_V41_PROJECTION_CALL')


def projected_query(layout,attn,result,n,hidden):
    """First uncompressed SWA layer only. Compressed and replay layouts require separate mapping."""
    error='TEXT_V41_PROJECTION'
    require(layout in ('query_qr_index','query_index') and n>0 and hidden.shape[0]>=n
            and attn.v41_impl.role.has_long_context is False and isinstance(result,tuple)
            and len(result)==(3 if layout=='query_qr_index' else 2)
            and result[-1] is None,error)
    q=result[0]
    require(isinstance(q,torch.Tensor) and q.shape==(n,attn.n_local_heads,attn.head_dim)
            and q.device==hidden.device and q.dtype==hidden.dtype,error)
    qr=None
    if layout=='query_qr_index':
        qr=result[1]
        require(isinstance(qr,torch.Tensor) and qr.ndim==2 and qr.shape[0]==n and qr.shape[1]>0
                and qr.device==hidden.device and qr.is_floating_point(),error)
    return q,qr


class DecoderNorm(TextOperand):
    model='v41'
    weight_offset=0

    def __init__(self,live):
        super().__init__(live)
        self.norm=live.module
        self.layout=projection_reader(live.impl)
        self.validated=False

    def attach(self):
        self.live._bind(self.norm,'forward',self.normalize)
        self.live._bind(self.live.impl,'forward',self.reader)
        self.live._bind(self.live.impl,'_prepare_inputs_and_caches',self.observe_projection)

    def observe_projection(self,base,attn,hidden_states,metadata,metadata_by_prefix):
        result=base(attn,hidden_states,metadata,metadata_by_prefix)
        if self.in_step() and self.live.pending is not None:
            try:
                tensor,info,delta,_=self.live.pending
                n=metadata.swa.num_actual_tokens
                require(attn is self.live.attn and same(hidden_states,tensor)
                        and not self.validated and n==info[1] and self.live.impl is attn.v41_impl,
                        'TEXT_V41_PROJECTION')
                q,qr=projected_query(self.layout,attn,result,n,tensor)
                self.validated=True
                if info[-1]:
                    delta.update(projected_q=_hash(q),projection_layout=self.layout)
                    if qr is not None:
                        delta['projected_qr']=_hash(qr)
            except Exception as exc:
                self.failure(exc)
        return result

    def reader(self,base,attn,positions,hidden_states,output=None):
        self.validated=False
        result=base(attn,positions,hidden_states,output)
        if not self.in_step() or self.refused or self.live.pending is None:
            return result
        try:
            tensor,info,delta,source=self.live.pending
            self.live.pending=None
            require(attn is self.live.attn and self.validated and positions is None and
                    same(hidden_states,tensor) and same(result,output) and
                    output.shape==hidden_states.shape, 'TEXT_V41_UNPROVEN_READ')
            self.finish(info,len(tensor),result,delta,source)
        except Exception as exc:
            self.failure(exc)
        return result


class V41Norm(SqueezeV1):
    def __init__(self,runner,module,ops,spec,*,measure=False):
        self._init_schedule(runner,module,ops,spec,measure)
        _,self.layer=first_decoder(runner)
        self.attn=self.layer.self_attn
        self.impl=self.attn.v41_impl
        self.tensor=module.weight
        self.path=DecoderNorm(self)
        require(self.bound(),'TEXT_REBOUND')

    @staticmethod
    def operands(module):
        w=module.weight
        return dict(shape=list(w.shape),dtype=str(w.dtype),epsilon=module.variance_epsilon,
                    sha256=_hash(w),bias_loaded=module.bias_loaded)

    def bound(self):
        return (self.module is self.layer.input_layernorm and self.module.weight is self.tensor
                and self.module.bias_loaded is False and self.layer.use_sequence_parallel is False
                and self.layer.self_attn is self.attn and self.attn.v41_impl is self.impl)

    def attach(self):
        require(not self.pins and not self.steps,'D032_ALREADY_ATTACHED')
        try:
            self._bind(self.runner,'execute_model',self.execute)
            self._bind(self.runner,'_prepare_inputs',self.prepare)
            self.path.attach()
        except Exception:
            self.detach()
            raise

    def execute(self,base,scheduler_output,*args,**kwargs):
        self.path.refused=False

        def forward(*a,**kw):
            result=base(*a,**kw)
            if self.pending is not None:
                self.path.failure(ValueError('TEXT_NORM_NOT_CONSUMED'))
            return result

        return super().execute(forward,scheduler_output,*args,**kwargs)

    def report(self):
        return dict(super().report(),role=self.spec.role.key,reader=self.spec.role.reader('v41'))


def norm_candidate(runner,identity):
    path,layer=first_decoder(runner)
    target=layer.input_layernorm
    attn=layer.self_attn
    impl=attn.v41_impl
    site=path+'.input_layernorm'
    for key,value in SOURCES.items():
        require(_digest(sys.modules.get(key))==value,'TEXT_SOURCE_DRIFT:'+key)
    model,attention,norm,custom=[sys.modules[k] for k in (MODEL,DSA,LAYER,CUSTOM)]
    require(type(layer) is model.DeepseekV41DecoderLayer and
            type(attn) is model.DeepseekV41Attention and
            type(target) is norm.AscendRMSNorm and type(impl) is attention.AscendDSAV41Impl,
            'TEXT_V41_TYPES')
    for obj,name,method in (
            (layer,'forward',model.DeepseekV41DecoderLayer.forward),
            (target,'forward',custom.CustomOp.forward),
            (target,'_forward_method',norm.AscendRMSNorm.forward_oot),
            (attn,'forward',model.DeepseekV41Attention.forward),
            (impl,'forward',attention.AscendDSAV41Impl.forward),
            (impl,'_prepare_inputs_and_caches',attention.AscendDSAV41Impl._prepare_inputs_and_caches)):
        bound=getattr(obj,name,None)
        require(getattr(bound,'__self__',None) is obj and
                getattr(bound,'__func__',None) is method,'TEXT_V41_METHOD:'+name)
    registered=runner.vllm_config.compilation_config.static_forward_context
    require(registered.get(attn.v41_layer_name) is attn and
            runner.model.get_submodule(site) is target and
            [n for n,m in runner.model.named_modules(remove_duplicate=False) if m is target]==[site],
            'TEXT_V41_REGISTRATION')
    require(layer.use_sequence_parallel is False,'TEXT_V41_SP_MAP_UNPROVEN')
    require(target.weight.dtype==torch.bfloat16 and target.weight.shape==(layer.hidden_size,)
            and target.bias_loaded is False and type(target.variance_epsilon) is float
            and 0<target.variance_epsilon<1,'TEXT_V41_NORM_LAYOUT')
    require(impl.role.has_long_context is False,'TEXT_V41_COMPRESSED')
    projection_reader(impl)
    ownership=decoder_heads(runner,layer,identity)
    plan=dict(sources=SOURCES,consumer=NORM.reader('v41'),name=attn.v41_layer_name,
              sequence_parallel=layer.use_sequence_parallel,
              overlap=impl.multistream_dsv4_dsa_overlap)
    require(type(plan['overlap']) is bool, 'TEXT_V41_STREAMS')
    replica=V41Norm.operands(target)
    proof=location_identity(identity,site,V41Norm.__name__,ownership,
                            dict(operands=replica,role=NORM.version,dispatch=plan))
    return (dict(site=site,method=V41Norm.__name__,role=NORM.key,dispatch=plan,
                 ownership=ownership,witness=proof,replica=replica),target,V41Norm)
