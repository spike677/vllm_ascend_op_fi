"""Match image-only inference and prove complete, replicated patch ownership."""
import inspect
import sys

import torch

from .quant_squeeze_v2 import require
from .service_admission import identify, location_identity, runner_api
from .service_destination_site import check_methods
from .service_profiles import Q4, V41
from .service_qsa_input import observe_source
from .service_visual import Q4Visual, V41Visual
from .service_visual_cache import local_only, worker

QMODEL = 'vllm.models.qwen4_exp.amd.model'
QTOWER = 'vllm.model_executor.models.qwen3_vl'
QCONV = 'vllm_ascend.ops.conv'
QBASE = 'vllm.model_executor.layers.conv'
VROOT = 'vllm_ascend.models.deepseek_v41.vl_model'
VTOWER = 'vllm_ascend.models.deepseek_v41.vision'
INTERFACE = {'q4': 'patch.conv3d.position_add.1', 'v41': 'patch.linear.norm1.1'}
SOURCES = {
    'q4': {
        QMODEL:'4c4b686cf97d2c5256a2305602d8b585a9f9b60e3a7eac6e0b7d91b2b3fb737e',
        QTOWER:'9cd791d5359f0f0daeea46dd00adb5b79afdb28dd3eee602b529e706adb13627',
        QCONV:'a68d3a61e13880cb94988c29cf2702b19dc08c09f3fa89aeb1c82da7f0af9365',
        QBASE:'2def9222052fd0734467e531a61b6c2996ca87693bc9b352caad0f349b2bb159',
    },
    'v41': {
        VROOT:'478009a71b95ec233610332a90cad5c8fde98d830dfe2fa5611d113a42830c6b',
        VTOWER:'b40a59a5a3bb8adf47cbcfaf024bc1d557db9dcf3ba89a519a6591f5906d9562',
    },
}


def _call(obj, name, count=1, **keywords):
    """Check the bound, synchronous call used by this tower without running it."""
    require(callable(getattr(type(obj), name, None)), 'PATCH_CALL:' + name)
    check_methods(obj, name)
    fn = getattr(obj, name)
    try:
        sig = inspect.signature(fn)
        sig.bind(*([None] * count), **keywords)
    except (ValueError, TypeError):
        raise ValueError('PATCH_CALL:' + name) from None
    require(not (inspect.iscoroutinefunction(fn) or inspect.isgeneratorfunction(fn)
                 or inspect.isasyncgenfunction(fn)) and keywords.keys() <= sig.parameters.keys(),
            'PATCH_CALL:' + name)


def inspect_tower(root, model):
    q4 = model=='q4'
    site = ('visual' if q4 else 'vision') + '.patch_embed.proj'
    tower = getattr(root,'visual' if q4 else 'vision',None)
    require(tower is not None and hasattr(tower,'patch_embed'), 'PATCH_NO_LIVE_TOWER')
    evidence = {}
    for key, digest in SOURCES[model].items():
        require(sys.modules.get(key) is not None, 'PATCH_MODULE:' + key)
        observe_source(sys.modules[key], key, (digest,), evidence)
    module = root.get_submodule(site)
    w,b = module.weight,module.bias
    require(module is tower.patch_embed.proj and not tower.training and not module.training
            and isinstance(w,torch.Tensor) and isinstance(b,torch.Tensor)
            and w.dtype==b.dtype and w.dtype in (torch.bfloat16,torch.float16,torch.float32)
            and w.device==b.device and b.shape==(len(w),)
            and w.untyped_storage().data_ptr()!=b.untyped_storage().data_ptr(),'PATCH_PARAMETERS')
    require([k for k,m in root.named_modules(remove_duplicate=False) if m is module]==[site],
            'PATCH_PROJECTION_ALIAS')
    _call(root,'_process_image_input', 1 if q4 else 4)
    _call(tower.patch_embed,'forward')
    _call(module,'forward')
    if q4:
        cls = sys.modules[QTOWER]
        require(isinstance(root,sys.modules[QMODEL].Qwen4ExpForConditionalGeneration)
                and type(tower) is cls.Qwen3_VisionTransformer
                and type(tower.patch_embed) is cls.Qwen3_VisionPatchEmbed
                and type(module) is sys.modules[QCONV].AscendConv3dLayer
                and not root.language_model_only and not root.use_data_parallel,
                'PATCH_REPLICATED_QWEN_TOWER')
        _call(tower,'forward',grid_thw=None)
        _call(tower,'prepare_encoder_metadata')
        _call(module,'forward_oot')
        _call(module,'_forward_conv')
        require(callable(getattr(torch.nn.functional, 'conv3d', None)) and callable(torch.ops.aten.add.Tensor),
                'PATCH_CONV_OPERATOR')
        patch = tower.patch_embed
        require(module._forward_method==module.forward_oot
                and module._forward_conv.__func__ is sys.modules[QBASE].Conv3dLayer._forward_conv
                and w.ndim==5 and tuple(w.shape[1:])==(getattr(patch,'in_channels',w.shape[1]),
                    patch.temporal_patch_size,patch.patch_size,patch.patch_size)
                and patch.hidden_size==len(w)
                and tuple(module.stride)==tuple(w.shape[2:])
                and tuple(module.padding)==(0,0,0) and tuple(module.dilation)==(1,1,1)
                and module.groups==1,'PATCH_CONV_LAYOUT')
    else:
        cls = sys.modules[VTOWER]
        require(isinstance(root,sys.modules[VROOT].AscendDeepseekV41ForCausalLM)
                and type(tower) is cls.DeepseekV41ViT
                and type(tower.patch_embed) is cls.DeepseekV41PatchEmbed
                and type(module) is torch.nn.Linear and len(tower.blocks)>0
                and w.ndim==2 and w.shape[1]==getattr(root.config,'vision_num_channels',w.shape[1]//root.config.vision_patch_size**2)*root.config.vision_patch_size**2
                and w.shape[0]==root.config.vision_dim, 'PATCH_LINEAR_LAYOUT')
        _call(root,'_encode_image',3)
        _call(tower,'forward',3)
        _call(tower.blocks[0],'forward',3)
        _call(tower.blocks[0].norm1,'forward')
        require(callable(getattr(torch.nn.functional, 'linear', None)), 'PATCH_LINEAR_OPERATOR')
    # PatchCall still verifies the actual projection arguments, output storage
    # and first reader on each invocation. Binding alone proves no consumption.
    return site,module,evidence


def candidate(runner, identity, role):
    from vllm.distributed.parallel_state import get_tp_group
    profile = identify(runner)
    require(profile in (Q4,V41), 'PATCH_UNKNOWN_MODEL')
    adapter = Q4Visual if profile is Q4 else V41Visual
    model = adapter.model
    require(runner_api(runner) in (('v2',) if model=='q4' else ('v1','v2')), 'PATCH_RUNNER')
    mm = runner.vllm_config.model_config.multimodal_config
    require(mm is not None and mm.get_limit_per_prompt('image')>0, 'PATCH_IMAGES_DISABLED')
    group = get_tp_group()
    members = list(group.ranks)
    require(members==identity['tp'] and group.world_size==len(members)
            and members[group.rank_in_group]==identity['rank'], 'PATCH_TP_MEMBERS')
    local_only(runner.vllm_config)
    site,module,evidence = inspect_tower(runner.model,model)
    worker(runner,model)
    state = adapter.operands(module)
    owner = dict(layout='replicated_patch',rank=identity['rank'],ordinal=group.rank_in_group)
    route = dict(model=model,interface=INTERFACE[model],group=members,reader=role.reader(model),
                 reset='local_encoder_cache',images=mm.get_limit_per_prompt('image'),
                 operation='conv3d' if model=='q4' else 'linear')
    method = adapter.__name__
    loc = location_identity(identity,site,method,owner,
                            dict(operands=state,role=role.version,dispatch=route))
    return (dict(site=site,method=method,role=role.key,dispatch=route,ownership=owner,
                 operands=state,replica=state,witness=loc,upstream=evidence),module,adapter)


def visual_dispatch(route):
    """Only legacy witnesses include source hashes. Never rewrite those witnesses."""
    model = route['model']
    require(model in INTERFACE, 'PATCH_DISPATCH')
    if 'sources' not in route:
        require(route.get('interface') == INTERFACE[model], 'PATCH_INTERFACE')
        return route
    sources = route['sources']
    require('interface' not in route and type(sources) is dict and sources.keys() == SOURCES[model].keys()
            and all(type(h) is str and len(h) == 64 and all(c in '0123456789abcdef' for c in h)
                    for h in sources.values()), 'PATCH_SOURCE_RECORD')
    return {k: v for k, v in route.items() if k != 'sources'}


def validate_group(sites,members,spec):
    require(len(sites)==len(members)==len(set(members)) and len(sites)>0,'PATCH_GROUP')
    route = visual_dispatch(sites[0]['dispatch'])
    model = route['model']
    op = route['operation']
    require(route['group']==list(members) and route['reader']==spec.role.reader(model)
            and type(route['images']) is int and route['images']>0 and route['reset']=='local_encoder_cache'
            and op==('conv3d' if model=='q4' else 'linear'), 'PATCH_DISPATCH')
    require(op=='conv3d' or spec.mode in ('image_previous','patch_input_e4m3fn'),
            'PATCH_CONV_REQUIRED')
    for i,(rank,s) in enumerate(zip(members,sites)):
        require(visual_dispatch(s['dispatch'])==route
                and s['ownership']==dict(layout='replicated_patch',rank=rank,ordinal=i)
                and s['operands']==s['replica']==sites[0]['operands'] and s['replica'],
                'PATCH_SHARD_OR_REPLICA')


class Inventory:
    """One declared image tower and first reader per Worker, shared across variants."""

    def __init__(self,runner,identity):
        from .environment import fingerprint
        from .service_catalogue import PATCH
        from .service_qsa_replicas import local_group
        self.members=local_group(identity)
        self.runner,self.identity=runner,identity
        self.boot=fingerprint(identity)
        self.record,self.module,self.adapter=candidate(runner,identity,PATCH)
        require(self.adapter is Q4Visual,'PATCH_DECLARED_MODEL')
        self.pins=self._pins()
        root=runner.model
        self.slots=((id(root),'_process_image_input'),(id(root.visual),'forward'),
                    (id(self.module),'forward'),(id(root.visual),'prepare_encoder_metadata'))

    def _pins(self):
        from vllm.distributed.parallel_state import get_tp_group
        root=self.runner.model
        tower=root.visual
        patch=tower.patch_embed
        m=self.module
        tp=get_tp_group()
        require(patch.proj is m and root.get_submodule(self.record['site']) is m
                and not tower.training and not m.training and not root.language_model_only
                and not root.use_data_parallel and m._forward_method==m.forward_oot
                and list(tp.ranks)==self.identity['tp'] and tp.ranks[tp.rank_in_group]==self.identity['rank']
                and tp.world_size==len(tp.ranks),'PATCH_BINDING_DRIFT')
        return (id(tp),id(root),id(tower),id(patch),root._process_image_input,
                tower.forward,tower.prepare_encoder_metadata,patch.forward,m.forward,
                m.forward_oot,m._forward_conv,m.stride,m.padding,m.dilation,m.groups,
                patch.patch_size,patch.temporal_patch_size,patch.hidden_size,
                self.runner.vllm_config.model_config.multimodal_config.get_limit_per_prompt('image'),
                tuple((id(t),t.data_ptr(),tuple(t.shape),t.stride(),t.dtype,t.device) for t in (m.weight,m.bias)))

    def target(self,name):
        from .environment import fingerprint
        from .service_catalogue import PATCH_NAMES
        require(name in PATCH_NAMES and fingerprint(self.identity)==self.boot
                and self.pins==self._pins(),'PATCH_BINDING_DRIFT')
        return self.record,self.module,self.adapter

    def discovery(self,names):
        # No trial ticket is read here. The controller checks every replica.
        try:
            return {n:dict(self.target(n)[0],candidate_only=True,reason='DP2_READ_ONLY') for n in names}
        except (ValueError,RuntimeError,LookupError,TypeError,AttributeError) as exc:
            return {n:dict(candidate_only=False,reason=str(exc)[:160]) for n in names}

    def resolve(self,name,boots):
        from .service_admission import permit
        from .service_worker import PROFILES, check_local_variant
        x=self.identity
        rec,module,adapter=self.target(name)
        check_local_variant(self.runner,PROFILES[x['profile']],name,module,x['runtime'],rec)
        token=permit(name,rec['witness'],x['rank'],self.members,boots)
        return dict(rec,permit=token),module,adapter


def linear_patch(tower,projection):
    """Unsharded, bias-free patchification with the positional add before ln_pre."""
    from .bindings.linear import calls
    edges=calls(type(tower).forward)
    require(isinstance(projection,torch.nn.Linear) and tower.conv1_linear is projection
            and projection.bias is None and projection.weight.shape==(projection.out_features,projection.in_features)
            and projection.weight.dtype==torch.bfloat16 and not projection.training
            and tuple(tower.ln_pre.normalized_shape)==(projection.out_features,)
            and {'self.conv1_linear','self.ln_pre'}<=set(edges),'PATCH_LINEAR_SITE')
