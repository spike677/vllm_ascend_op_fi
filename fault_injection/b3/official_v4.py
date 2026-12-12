"""V4 0731 on the stock 0.30 A3 image. Development trials, no qualification."""
import inspect
from .unreviewed_path import UnreviewedPath

IMAGE = 'sha256:77aea90962507771cfaf5304c926ee3f3539907eb59d37edb560177e7e7b4033'
MODEL = 'vllm_ascend.models.deepseek_v4.model.AscendDeepseekV4ForCausalLM'
RUNNER = 'vllm_ascend.worker.model_runner_v1.NPUModelRunner'
HEAD = 'vllm_ascend.ops.vocab_parallel_embedding.AscendParallelLMHead'
PROCESSOR = 'vllm_ascend.ops.vocab_parallel_embedding.AscendLogitsProcessor'
TP = 'tp.collective_buffers'
LOGITS = 'decoder.logits'
ENTRY = 'b3.row38.communication_quant.entry'
TRIALS = {TP:[ENTRY], LOGITS:['generic.logits.random']}
SOURCES = {'vllm_ascend/models/deepseek_v4/model.py': 'e834918a8c9f9458452a437e8c4a66d25e76c816758358edf3eef06dc0588c71',
 'vllm_ascend/worker/model_runner_v1.py': '7fdd01b9e77c69a93282a7ca8e63bd80f30b3781e85a62369264efd5c312f75e',
 'vllm_ascend/distributed/device_communicators/npu_communicator.py': '90aaa39c4d53caecb5493ba00a45d953e89992cff5d2d5996388781aa302d5a8',
 'vllm/distributed/parallel_state.py': 'd9b10ad56833ebc08a753e1a050ef0989c30d4134021b7b7b00150b7bd01adc6',
 'vllm_ascend/patch/worker/patch_distributed.py': '7ea4353f2dd0fa7cd222e47617b03074b678225dd6d7595a0c3e3d85e3c38943',
 'vllm/distributed/device_communicators/base_device_communicator.py': '4a7670f12ed7c7621b25d476e2687c24ca01f3be183fff4a6a25337596fe506b',
 'vllm_ascend/ops/vocab_parallel_embedding.py': '800bf3a92f54ec3c15f967f94e40bc0f811507c1c23b724bf66beb53b8631d2a',
 'vllm/model_executor/layers/logits_processor.py': '6b0603d67b0c756253c2fdc882a3896d2e873a16e9aa2ef877aabca8d36bdb5f',
 'vllm/model_executor/layers/vocab_parallel_embedding.py': 'd42574ac79bd7d7847548784d2272c7c40cbd93fe6cdadb15e8c2db79d2074d7',
 'vllm/model_executor/custom_op.py': '967b74c14b8a8e69af8828300414fbd3a6954ec573a253ca0f67aa02b0ed473f',
 'vllm/distributed/communication_op.py': '3c3f8ac60db38ece891d39dc1e2f6f1947ad438685893d2e5777d072320bd1b8',
 'vllm_ascend/ops/fused_moe/fused_moe.py': '6b4fd51a3fbd872fa5fcd306ed3d48add6bbe24f2922c59350e518d7ff18abaa'}


def reviewed(image):
    if image != IMAGE:
        return None
    refs = [dict(path=k,sha256=v) for k,v in SOURCES.items()]
    roles, wiring = {}, {}
    for role,names in TRIALS.items():
        collective = role == TP
        component = 'communication' if collective else 'logits'
        protocol = dict(
            component=component,
            producer='actual TP GroupCoordinator.all_reduce input' if collective else 'compute_logits on selected rows',
            consumers=['NPUCommunicator.all_reduce'] if collective else ['sample_tokens'],
            boundary='private BF16 send buffer' if collective else 'gathered, unpadded vocabulary',
            binding='eager single-engine TP8 and EP8, V1 only',
            recovery='detach private transform, audit all workers and repeat the request',
            source_evidence=refs)
        conditions=dict(component_protocol='Exact installed source and live method checks.',
            producer_consumer='Check numeric consumption on each rank, excluding direct dispatcher bypasses.',
            sharing='No caller buffer write. No routing between unrelated groups.',
            unique_boundary='One TP coordinator.' if collective else 'Exactly one untied standard LM head.',
            lifecycle_recovery='Only private transient results. Require a fresh restored request.')
        wiring[role]=dict(reviewed_internal_names=names,source_evidence=refs,runtime_requirements=['v4_eager_v1'],
            conditions={k:dict(state='MATCHED',reason=v,evidence=refs) for k,v in conditions.items()})
        roles[role]=dict(role=role,selector=None if collective else ('language',('lm_head',)),
            implementations={} if collective else {HEAD:next(r for r in refs if r['path']=='vllm_ascend/ops/vocab_parallel_embedding.py')},
            component_type=[component],protocols=[protocol],binding_phase='after_load_and_patches_before_arm',
            qualification='UNVERIFIED_BINDING',qualification_granted=False)
    return dict(profile='v4_a3_v1',sources=SOURCES,roles=roles,model_role_wiring={MODEL:wiring},model_types=[MODEL])


def require(condition,reason):
    if not condition:
        raise UnreviewedPath('M2_V4_'+reason)


def environment(cfg):
    import torch
    pc=getattr(cfg,'parallel_config',None)
    mc=getattr(cfg,'model_config',None)
    require(getattr(mc,'enforce_eager',None) is True and getattr(mc,'dtype',None)==torch.bfloat16,'EAGER_BF16')
    require(getattr(pc,'tensor_parallel_size',None)==8 and getattr(pc,'enable_expert_parallel',None) is True
            and all(getattr(pc,k,None)==1 for k in ('data_parallel_size','pipeline_parallel_size',
                     'prefill_context_parallel_size','decode_context_parallel_size')),'TP8_EP8_DP1')
    require(getattr(pc,'enable_dbo',None) is False and getattr(cfg,'speculative_config',None) is None
            and getattr(cfg,'lora_config',None) is None,'ALTERNATE_EXECUTION')
    require(getattr(getattr(cfg,'scheduler_config',None),'async_scheduling',None) is False
            and getattr(getattr(cfg,'cache_config',None),'enable_prefix_caching',None) is False,'SCHEDULER')


def check(registry,role):
    from .component_registry import qualified
    from .runner_source_contracts import verify_runner
    model=registry.model
    runner=registry.runner
    require(qualified(type(runner))==RUNNER and getattr(runner,'model',None) is model,'RUNNER')
    environment(getattr(runner,'vllm_config',None))
    registry.source(type(runner))
    try:
        verify_runner(runner,'stored_batch')
    except ValueError as exc:
        raise UnreviewedPath('M2_V4_C37:'+str(exc)) from exc
    from vllm.distributed.parallel_state import get_tp_group,get_ep_group
    from torch import distributed as dist
    tp,ep=get_tp_group(),get_ep_group()
    for getter,group in ((get_tp_group,tp),(get_ep_group,ep)):
        registry.source(getter)
        require(list(group.ranks)==list(range(8)) and dist.get_world_size(group.cpu_group)==8 and
                dist.get_rank(group.cpu_group)==group.rank_in_group==dist.get_rank(),'GROUP_MEMBERS')
    if role==LOGITS:
        from .head_protocol import check as check_head
        head=getattr(model,'lm_head',None)
        processor=getattr(model,'logits_processor',None)
        require(qualified(type(head))==HEAD and qualified(type(processor))==PROCESSOR,'HEAD_TYPE')
        require(getattr(processor,'org_vocab_size',None)==getattr(model.config,'vocab_size',-1),'VOCABULARY')
        for obj,names in ((model,('compute_logits',)),(processor,('forward','_get_logits','_get_logits_normal','_apply_head','_gather_logits')),
                          (head.quant_method,('apply',))):
            for name in names:
                fn=getattr(obj,name,None)
                require(callable(fn) and getattr(fn,'__self__',None) is obj and
                        getattr(fn,'__func__',None) is inspect.getattr_static(type(obj),name,None),'BINDING_'+name)
                registry.source(fn)
        check_head(registry,model,runner,tp_group=tp)
