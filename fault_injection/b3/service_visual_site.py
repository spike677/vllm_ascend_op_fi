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
                and w.ndim==5 and tuple(w.shape[1:])==(3,2,16,16)
                and (patch.hidden_size,patch.temporal_patch_size,patch.patch_size)==(len(w),2,16)
                and tuple(module.stride)==tuple(w.shape[2:])
                and tuple(module.padding)==(0,0,0) and tuple(module.dilation)==(1,1,1)
                and module.groups==1,'PATCH_CONV_LAYOUT')
    else:
        cls = sys.modules[VTOWER]
        require(isinstance(root,sys.modules[VROOT].AscendDeepseekV41ForCausalLM)
                and type(tower) is cls.DeepseekV41ViT
                and type(tower.patch_embed) is cls.DeepseekV41PatchEmbed
                and type(module) is torch.nn.Linear and len(tower.blocks)>0
                and w.ndim==2 and w.shape[1]==3*root.config.vision_patch_size**2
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
    require(runner_api(runner)==('v2' if model=='q4' else 'v1'), 'PATCH_RUNNER')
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
