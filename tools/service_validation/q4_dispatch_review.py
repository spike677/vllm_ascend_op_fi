"""Offline differential of the two reviewed Qwen4 stacks, never used at startup.

Only byte-pinned definitions are executed. Devices, collectives and effective
flags are substitutes. This verifies Python decisions, not a kernel or ABI.
"""
import ast
import __future__
from enum import Enum
from hashlib import sha256
from types import SimpleNamespace as Box

import torch


MOE='ops/fused_moe/'
SOURCES={
    'ascend_forward_context.py':'45d418af1c98e88bcfd94d004990d58b81c0c64421d121d960f09fec671ad579',
    MOE+'fused_moe.py':'a8201b73c54908c183b2647f70b0b7dc53bab3d84341f6a3b5a5a80f7e2c4666',
    MOE+'shared_experts.py':'d8c966c74375c09a3524e2199a7b37b63197445e6b9dfef8fb2a550ea9f55c60',
    MOE+'moe_utils.py':'9bc2ff1b61a4f24437841fc266de1191e7a3e7c3c2f4d0e30ecebc7fcff802ac',
    'ops/register_custom_ops.py':'439e4554e3149d028dc73db1fb3c43f707a24e139a525c7295d9d167fd55093e',
    'ascend_config.py':'7ec1cb893e5da2df13b2108b530d61cb9d76e50bd58bff261a826356d849698d',
    'device/hardware_profile.py':'9be7cc39920838a438ffc06535462a047ca9fcad2c01fc7de928069210721125',
}
POLICIES=Enum('Policy','CAPACITY_AND_EXPERT_DENSITY FUSED_OR_CAPACITY CAPACITY_AND_WORLD_SIZE ALLGATHER')
COMM=Enum('Method','ALLGATHER ALLTOALL MC2 FUSED_MC2')
LAYOUT=Enum('Layout','TENSOR_PARALLEL SEQUENCE_PARALLEL_SEDP SEQUENCE_PARALLEL_ONLY '
                    'SHARED_EXPERT_DATA_PARALLEL_ONLY FINE_GRAINED_TENSOR_PARALLEL')


def require(condition,code):
    if not condition:
        raise ValueError('Q4_REPLAY_'+code)


def sources(base):
    verified={}
    for rel,expected in SOURCES.items():
        src=(base/rel).read_bytes()
        require(sha256(src).hexdigest()==expected,'UNREVIEWED_SOURCE_'+rel)
        verified[rel]=ast.parse(src,filename=rel)
    return verified


def load(trees,rel,names,env):
    def selected(node):
        if isinstance(node,ast.FunctionDef):
            return node.name in names
        return (isinstance(node,ast.Assign) and len(node.targets)==1
                and isinstance(node.targets[0],ast.Name) and node.targets[0].id in names)
    defs=sorted((node for node in ast.walk(trees[rel]) if selected(node)),key=lambda x:x.lineno)
    require(len(defs)==len(names),'AMBIGUOUS_SOURCE_'+rel)
    module=ast.Module(body=defs,type_ignores=[])
    exec(compile(module,rel,'exec',flags=__future__.annotations.compiler_flag),env)
    require(set(names)<=env.keys(),'DEFINITION_'+rel)


def branch_methods(trees,capacity):
    config=Box(parallel_config=Box(enable_expert_parallel=True,world_size_across_dp=4,
               tensor_parallel_size=2,pipeline_parallel_size=1),
               model_config=Box(get_num_experts=lambda:256),lora_config=None)
    state=Box()
    env=dict(MoECommType=COMM,MoECommPolicy=POLICIES,SharedExpertParallelMode=LAYOUT,
             QuantType=Box(NONE=None),get_mc2_tokens_capacity=lambda:capacity,
             is_moe_model=lambda cfg:True,get_current_hardware_profile=lambda:state,
             use_cann_megamoe=lambda cfg:state.mega,get_ascend_config=lambda:state,
             get_ep_group=lambda:Box(world_size=4),logger=Box(debug=lambda *args:None),
             _EXTRA_CTX=state, get_forward_context=lambda:state,torch=torch,nn=torch.nn,
             _PAD_ZERO_BLOCKS={},get_current_vllm_config_or_none=lambda:config)
    load(trees,'ascend_forward_context.py',[
        '_select_capacity_and_expert_density_moe_comm_method','_select_fused_or_capacity_moe_comm_method',
        '_select_capacity_and_world_size_moe_comm_method','_MOE_COMM_SELECTORS','select_moe_comm_method'],env)
    load(trees,MOE+'moe_utils.py',['_pad_tokens_with_cat'],env)
    load(trees,MOE+'shared_experts.py',[
        'parallel_mode','_prepare_local_dp_input','_finalize_local_dp_output'],env)
    load(trees,MOE+'fused_moe.py',[
        '_should_reduce_routed_before_combine','_get_shared_expert_parallel_mode',
        '_fused_output_is_reduced','_combine_shared_and_routed_output'],env)
    load(trees,'ops/register_custom_ops.py',[
        '_routed_output_is_reduced','_maybe_all_reduce_tensor_model_parallel_impl'],env)
    return state,config,env


def communication(base,device,*,capacity=128):
    """Capacity is a boundary fixture, never inferred from the HTTP batch."""
    trees=sources(base)
    cpu,config,ops=branch_methods(trees,capacity)
    policies={'A2':POLICIES.CAPACITY_AND_EXPERT_DENSITY,'A3':POLICIES.FUSED_OR_CAPACITY}
    cpu.moe_comm_policy=policies[device]
    results=[]
    for fused,mega in [(0,False),(1,False)]+([(1,True)] if device=='A3' else []):
        cpu.enable_fused_mc2=fused
        cpu.mega=mega
        for widths in ((1,1),(8,1),(4,4),(7,1),(capacity,8),(8,capacity+1),(4096,1)):
            method=ops['select_moe_comm_method'](max(widths),config)
            cpu.moe_comm_type=method
            for sp in (False,True):
                shared=Box(weights_replicated=True,
                           moe_config=Box(tp_group=Box(world_size=2),is_sequence_parallel=sp))
                shared.parallel_mode=lambda:ops['parallel_mode'](shared)
                runner=Box(ascend_shared_experts=shared,routed_output_transform=None,
                           moe_config=Box(is_sequence_parallel=sp,tp_size=1,ep_size=4))
                runner._get_shared_expert_parallel_mode=lambda:ops['_get_shared_expert_parallel_mode'](runner)
                cpu.no_compile_layers={'layer':runner}
                early=ops['_should_reduce_routed_before_combine'](runner)
                internal=ops['_fused_output_is_reduced'].__get__(runner,type(runner))
                require(ops['_routed_output_is_reduced']('layer')==internal,'REDUCTION_POLICY')
                called=[]
                ops['tensor_model_parallel_all_reduce']=lambda t:called.append('tp_sum') or t
                if early or not sp:
                    ops['_maybe_all_reduce_tensor_model_parallel_impl'](torch.ones(1),'layer')
                require(len(called)==int(method==COMM.ALLGATHER and not sp),'SUM_DISPATCH')
                # Group sequence and whether a real MoE backend was chosen
                # must be established separately using the stack's actual calls.
                results.append(dict(dp_execution_width=widths,sp=sp,enable_fused_mc2=fused,
                    mega_helper=mega,method=method.name,shared=shared.parallel_mode().name,
                    routed_already_reduced=internal,pre_merge_check=early,
                    tp_sum_calls=len(called)))
    splits=[]
    for n in (1,2,3,7,8,31,32,127,128,129):
        original=torch.arange(n*2,dtype=torch.float32).reshape(n,2).bfloat16()
        parts=[]
        owners=[]
        for i in range(2):
            group=Box(rank_in_group=i,world_size=2,all_gather=lambda x,dim:torch.cat(parts,dim=dim))
            instance=Box(moe_config=Box(tp_group=group))
            part,meta=ops['_prepare_local_dp_input'](instance,original)
            require(meta==(n,n%2) and len(part)==(n+1)//2,'SHARED_SPLIT')
            parts.append(part)
            owners.append(instance)
        for i,owner in enumerate(owners):
            joined=ops['_finalize_local_dp_output'](owner,parts[i],meta)
            require(torch.equal(original,joined),'SHARED_CROP')
            for plain in (False,True):
                routed=torch.ones_like(joined)
                out=ops['_combine_shared_and_routed_output'](Box(_plain_tail_add=plain),joined,routed)
                require(torch.equal(out,original+routed),'TAIL_ADD')
        splits.append(dict(rows=n,parts=list(map(len,parts)),pad=meta[1]))
    return dict(device_assumption=device,policy=cpu.moe_comm_policy.name,mc2_capacity_fixture=capacity,
                methods=results,shared_split_controls=splits,real_communication=False,
                real_consumption=False,qualification_granted=False)
