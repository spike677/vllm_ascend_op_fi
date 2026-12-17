"""Test-only authority for two private, bounded, pre-authorized blue TP2 cases.

Never imported by the product. There is no production grant generator.
"""
import hashlib
import json
import os
from pathlib import Path
import time

WHEEL='38d1a5c668280a45f3b9f8bd865415cdb68054fa802167e2796e77da12cbd611'
PERMIT=Path('/tmp/dcatpfi/projection-trial.json')
Q4=('sha256:0e8b443dc96e2b6e66180ee657e735240356a9bbb64b6362644cfa2d599ea7e7',
    'cac49aa8fbd2fbfb520a6346bba150b469100e5261bd783b82bff72afeae3e3d',
    'language_model.model.layers.3.self_attn.qkv_proj')
V41=('sha256:d5492ecfdb3071ff2d4bae3f849245014c54b63035d9eefb35243869461ddae1',
     {'config.json':'5513c7f49b4bc3d5bb51619171e3ba710a71532a5cf7084b3c7ca6df6af656da',
      'quant_model_description.json':'09fe943ab18c0bef32d3795e2d7359ae7fab5285f0ad83cf2de2b99fc1c55afa'},
     'language_model.model.layers.1.self_attn.indexer.wq_b')
QSA_WHEEL='f7bcbe2ed9c78941a661cc0ac6de1d713cf11eee3871faffaa5d952e18369ffb'
CONTRACT_WHEEL='284f059d271b746454657a7b494965e00e28371ecf11c949209cc152a84ed3cb'
ROLE_WHEEL='2b4f499dca81c35227c718e7c157a9a00586bbf7e6624d867cad345fd53bef5c'
SWA_WHEEL='6a46e9a65f52baa0e276ff0cd6ac7c999af321c3c8b5e1c05d3cbfd832b0ec5a'
# The earlier dev1510 binding refused the patched upstream class before any grant.
ALIAS_WHEEL='6e4aef791541340430b2e380e65a59fcedff886d3158f106ec52262aac54d43e'
ALIAS_NAME='b3.row15.alias_write_loss'
CACHE_WHEEL='000ae1a1d82655f8c171a0922287ed1b14dc3729925626aaff90a2e0815cf2c7'
CACHE_NAMES=('b3.row14.key_integer_quant.token_post','b3.row40.kv_misdirect.in_block')
JOINT_WHEEL='2b2e21bcb21b6ae2c1b457a385c797fec3d47667ff0b8698eff8810771f4dadb'
JOINT_NAMES=(ALIAS_NAME,*CACHE_NAMES)
KEY_WHEEL='40b92fcc9cc42e5e16b8f1cb9fbf18d1dd9e98f29d6c7bd12c034863127b0041'
MLP_WHEEL='82df65fb27a57bee55006e27ee7fcf84780203860b5ce1a970d48fd0d28f0ba2'
MLP_NAME='b3.row7.mlp_contribution_loss'
INDEX_WHEEL='a7214c30b819b0e5faf144a86ee64191552c547f7cb91785cc1356114aa6cb0e'
MOE_WHEEL='755e2a3301222654c94b6ddfe5dbc9decaabcb64eee8739d55c6afad7394545e'
REPLAY_WHEEL='21fe890339bbd82bb2fc2a14f9070aa58eade2e05596777e023902635e35f43f'
MOE_NAMES=('b3.row7.expert_overflow','b3.row13.router_round')
TAIL_WHEEL='72e0ce0ad8c94e93f2e484580622078912c26e69ef3fdc23a33e30402ad906b6'
TAIL_NAME='b3.row41.kv_tail_corruption'
GATE_WHEEL='25c4c9926381803bebf7bc3827b259b3322f935fdcb3e7642a5caac4f57a0f81'
GATE_NAME='b3.row3.activation_precision'
VOCAB_REPLAY_WHEEL='fb5cc75f72f580ad2a892a518ccc55d2936d96428f5e60db5f97e7e4d28fdae4'
VOCAB_WHEEL='438c22d8700a3410a6b6c22d715424d92b6342b6decf59b20d492cce4f3e70ec'
VOCAB_NAME='b3.row12.vocabulary_collapse'
ORDER_WHEEL='6a9342f2ed55ae1e524290e9f9b350e0c758ca67f8988b46230cf466cc0889b6'
ORDER_NAME='b3.row19.accumulation_precision'
OUTPUT_WHEEL='2c45d48c154de7d72932313832025c798f5bb6b6798832f07f0f16161175bb54'
OUTPUT_NAME='b3.row23.nonfinite_projection'
# dev30 refused both ranks at drained. Keep the archived inputs read-only.
SAMPLING_FIRST_REFUSAL='0135d90a508b646cd3d916dcc1de8bd19d31a7774ad0c7b7f2305fdcc4909d9d'
SURVEY_WHEEL='ff4d117e4f1751be7c9f72d70c8414e121e6e8afa4d8a2f90278d4decc95184d'
CONTROL_WHEEL='34264e4f8efdca30acea8a7b195644e50148868865ee826c9f25dde008bdc47f'
SURVEY_BUILDS=(SURVEY_WHEEL,CONTROL_WHEEL)
ATTENTION_WHEEL='352e97fef6d90a8ed56ea9e71d7114ae46f540ccd847fa1434df7f793041f262'
ATTENTION_FIX='638f0a6cac19bf969aacf2e5723d90789108fb478c86535f0b803762273ee8a7'
ATTENTION_BUILDS=(ATTENTION_WHEEL,ATTENTION_FIX)
VISUAL_WHEEL='51aa94660604f645c2d5ec589deb281ae66fb4f7efb67f406730fc4df9938a97'
VISUAL_NAMES=frozenset(('b3.row16.visual_compute_precision','b3.row17.spatial_padding',
                        'b3.row32.visual_input_quant','b3.row20.image_previous'))
ATTENTION_RUNS={'q4':'roles-measure','v41':'roles-long-measure'}
SAMPLING_WHEEL='a93640d6bfdbc7334464452343bf80f2f73be9b3a20c6011ab5ba6fe0984e934'
SAMPLING_NAME='b3.row24.sampling_noise_bias'
REPLAY_OUTPUT_WHEEL='1a027dd8ad6b91ef1c2ecfd17e4c4e0e74f4c167a18c5d8a08d551b3e1796db2'
OUTPUT_BUILDS=(OUTPUT_WHEEL,REPLAY_OUTPUT_WHEEL)
RANGE_WHEEL='4a0b601698da741868ffd21394c56e6843ff3e9482e40c713e7d57aec914620c'
RANGE_V41_WHEEL='f509aefbaf16c54a45bf5169f96601010ffb079a995f9e12a06f7938d501de96'
RANGE_BUILDS=(RANGE_WHEEL,RANGE_V41_WHEEL)
RANGE_NAME='b3.row39.accumulation_range'
DESTINATION_WHEEL='671bb92f6480aaea837e04824c5eb3a89214df811e89a9dc24b8f1b9556b577a'
DESTINATION_NAME='b3.row26.attention_destination'
MASS_WHEEL='da146db46cd48be85af1ae97e43bead101b99b9f6ced012775dceb47a409a302'
MASS_NAME='b3.row28.attention_denominator_proxy'
ROLE_BUILDS=(MASS_WHEEL,DESTINATION_WHEEL,*RANGE_BUILDS,REPLAY_OUTPUT_WHEEL,SAMPLING_WHEEL,OUTPUT_WHEEL,ORDER_WHEEL,VOCAB_WHEEL,VOCAB_REPLAY_WHEEL,GATE_WHEEL,ROLE_WHEEL,SWA_WHEEL,ALIAS_WHEEL,CACHE_WHEEL,JOINT_WHEEL,KEY_WHEEL,MLP_WHEEL,MOE_WHEEL,TAIL_WHEEL,REPLAY_WHEEL)


def sampling_checks():
    import importlib.util
    directory=Path(__file__).resolve().parent
    source=(directory.parent/'service_validation' if directory.name=='weekend_lab' else directory)/'sampling.py'
    spec=importlib.util.spec_from_file_location('sampling_evidence',source)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(module.NAME==SAMPLING_NAME,'SAMPLING_REVIEW_PROVIDER')
    return module


def output_checks():
    import importlib.util
    directory=Path(__file__).resolve().parent
    source=(directory.parent/'service_validation' if directory.name=='weekend_lab' else directory)/'nonfinite.py'
    spec=importlib.util.spec_from_file_location('nonfinite_evidence',source)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(module.NAME==OUTPUT_NAME,'OUTPUT_REVIEW_PROVIDER')
    return module


def reduction_checks():
    """Load the identical standalone evidence checker in the lab and in /trial."""
    import importlib.util
    directory=Path(__file__).resolve().parent
    source=(directory.parent/'service_validation' if directory.name=='weekend_lab' else directory)/'reduction.py'
    spec=importlib.util.spec_from_file_location('reduction_evidence',source)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(module.NAME==ORDER_NAME, 'ORDER_REVIEW_PROVIDER')
    return module


def mass_checks():
    import importlib.util
    directory=Path(__file__).resolve().parent
    source=(directory.parent/'service_validation' if directory.name=='weekend_lab' else directory)/'replay_evidence.py'
    spec=importlib.util.spec_from_file_location('replay_evidence',source)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(module.NAME==MASS_NAME,'KEY_MASS_REVIEW_PROVIDER')
    return module


def attention_checks(role):
    require(role in ('attention_key_mass','residual_destination'),'ATTENTION_CHECKS')
    return mass_checks() if role=='attention_key_mass' else destination_checks()


def destination_checks():
    import importlib.util
    directory=Path(__file__).resolve().parent
    source=(directory.parent/'service_validation' if directory.name=='weekend_lab' else directory)/'destination_evidence.py'
    spec=importlib.util.spec_from_file_location('destination_evidence',source)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(module.NAME==DESTINATION_NAME,'DESTINATION_REVIEW_PROVIDER')
    return module


def range_checks(micro=False):
    import importlib.util
    directory=Path(__file__).resolve().parent
    source=(directory.parent/'service_validation' if directory.name=='weekend_lab' else directory)/('range_v41.py' if micro else 'range_evidence.py')
    spec=importlib.util.spec_from_file_location('range_evidence',source)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(module.NAME==RANGE_NAME,'RANGE_REVIEW_PROVIDER')
    return module


def load_targets(artifact,model=None):
    if artifact==MASS_WHEEL:
        require(model in ('q4','v41'),'KEY_MASS_TRIAL_MODEL')
        return (MASS_NAME,)
    if artifact==DESTINATION_WHEEL:
        require(model in ('q4','v41'),'DESTINATION_TRIAL_MODEL')
        return (DESTINATION_NAME,)
    if artifact in RANGE_BUILDS:
        require(model==('v41' if artifact==RANGE_V41_WHEEL else 'q4'),'RANGE_TRIAL_MODEL')
        return (RANGE_NAME,)
    if artifact==SAMPLING_WHEEL:
        require(model in ('q4','v41'),'SAMPLING_TRIAL_MODEL')
        return (SAMPLING_NAME,)
    if artifact==REPLAY_OUTPUT_WHEEL:
        require(model=='v41','OUTPUT_REPLAY_MODEL')
        return (OUTPUT_NAME,)
    if artifact==OUTPUT_WHEEL:
        require(model in ('q4','v41'),'OUTPUT_TRIAL_MODEL')
        return (OUTPUT_NAME,)
    if artifact==ORDER_WHEEL:
        require(model in ('q4','v41'),'ORDER_TRIAL_MODEL')
        return (ORDER_NAME,)
    if artifact==VOCAB_WHEEL:
        require(model in ('q4','v41'),'VOCAB_TRIAL_MODEL')
        return (VOCAB_NAME,)
    if artifact==GATE_WHEEL:
        require(model in ('q4','v41'),'GATE_TRIAL_MODEL')
        return (GATE_NAME,)
    if artifact==TAIL_WHEEL:
        require(model in ('q4','v41'),'TAIL_MODEL')
        return (TAIL_NAME,)
    if artifact==REPLAY_WHEEL:
        require(model=='v41','MOE_REPLAY_MODEL')
        return MOE_NAMES
    if artifact==MOE_WHEEL:
        require(model in ('q4','v41'),'MOE_MODEL')
        return MOE_NAMES
    if artifact==MLP_WHEEL:
        return (MLP_NAME,)
    if artifact==KEY_WHEEL:
        require(model in ('q4','v41'),'CACHE_MODEL')
        return JOINT_NAMES if model=='v41' else CACHE_NAMES
    if artifact==JOINT_WHEEL:
        return JOINT_NAMES
    if artifact==CACHE_WHEEL:
        return CACHE_NAMES
    return (ALIAS_NAME,) if artifact==ALIAS_WHEEL else ROLE_STRESS
NORM_NAMES=frozenset(('b3.row18.norm_output','b3.row30.norm_variance_over','b3.row30.norm_variance_under'))
CLIP='b3.row6.position_clip'
TEXT_NAMES=NORM_NAMES|{'b3.row22.position_row_swap',CLIP}
TEXT_OPS=('roles','roles-measure','roles-long','roles-long-measure','roles-load','roles-long-load')
ROLE_STRESS=('b3.row30.norm_variance_over','b3.row22.position_row_swap')
QSA_TARGET='b3.row20.input_buffer_swap'
QSA_PATH='41dcfe193e562b4b2f93b2f93ea14e6d396322a93ee71281c7b0f583d9f4179f'
SHARED='b3.row10.batch_scale_crowding'
LOAD_TARGETS=frozenset((SHARED,'b3.row10.scale_overestimate','b3.row21.weight_scale_corruption'))
REVIEWED=frozenset((SHARED,'b3.row20.input_buffer_swap','b3.row11.activation_requant',
                    'b3.row37.rounding_bias','b3.row9.quant_saturation','b3.row10.scale_overestimate',
                    'b3.row31.scale_transfer_corruption','b3.row2.weight_requant',
                    'b3.row21.weight_scale_corruption'))


def require(test,reason):
    if not test:
        raise ValueError(reason)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def hex_id(value,size=64):
    return isinstance(value,str) and len(value)==size and all(c in '0123456789abcdef' for c in value)


def catalogue(build):
    if build['sha256'] in (ATTENTION_FIX,VISUAL_WHEEL):
        return catalogue(dict(sha256=MASS_WHEEL))|VISUAL_NAMES
    if build['sha256']==ATTENTION_WHEEL:
        return catalogue(dict(sha256=MASS_WHEEL))
    if build['sha256']==MASS_WHEEL:
        return catalogue(dict(sha256=DESTINATION_WHEEL))|{MASS_NAME}
    if build['sha256']==DESTINATION_WHEEL:
        return catalogue(dict(sha256=RANGE_V41_WHEEL))|{DESTINATION_NAME}
    if build['sha256'] in RANGE_BUILDS:
        return catalogue(dict(sha256=SAMPLING_WHEEL))|{RANGE_NAME}
    if build['sha256'] in (*SURVEY_BUILDS,SAMPLING_WHEEL,REPLAY_OUTPUT_WHEEL):
        return catalogue(dict(sha256=OUTPUT_WHEEL))|{SAMPLING_NAME}
    if build['sha256']==OUTPUT_WHEEL:
        return catalogue(dict(sha256=ORDER_WHEEL))|{OUTPUT_NAME}
    if build['sha256']==ORDER_WHEEL:
        return catalogue(dict(sha256=VOCAB_WHEEL))|{ORDER_NAME}
    if build['sha256'] in (VOCAB_WHEEL,VOCAB_REPLAY_WHEEL):
        return catalogue(dict(sha256=GATE_WHEEL))|{VOCAB_NAME}
    if build['sha256']==GATE_WHEEL:
        return catalogue(dict(sha256=TAIL_WHEEL))|{GATE_NAME}
    if build['sha256'] in (TAIL_WHEEL,REPLAY_WHEEL):
        return REVIEWED|TEXT_NAMES|{ALIAS_NAME,*CACHE_NAMES,MLP_NAME,*MOE_NAMES,TAIL_NAME}
    if build['sha256'] in (MOE_WHEEL,INDEX_WHEEL):
        return REVIEWED|TEXT_NAMES|{ALIAS_NAME,*CACHE_NAMES,MLP_NAME,*MOE_NAMES}
    if build['sha256']==MLP_WHEEL:
        return REVIEWED|TEXT_NAMES|{ALIAS_NAME,*CACHE_NAMES,MLP_NAME}
    if build['sha256'] in (CACHE_WHEEL,JOINT_WHEEL,KEY_WHEEL):
        return REVIEWED|TEXT_NAMES|{ALIAS_NAME,*CACHE_NAMES}
    if build['sha256']==ALIAS_WHEEL:
        return REVIEWED|TEXT_NAMES|{ALIAS_NAME}
    return REVIEWED|TEXT_NAMES if build['sha256'] in ROLE_BUILDS else REVIEWED


def text_waves():
    # Multiple real prefill lengths in one batch. Keep the first tokens distinct between
    # waves so the first 4096 positions cannot all be served from a warm prefix.
    def long(i):
        return [400+i]+[51+((j+17*i)%200) for j in range(4097)]
    return [[long(i)]+[list(range(800+j,864+j)) for j in range(n-1)]
            for i,n in enumerate((1,1,2,3))]


def reviewed_scope(build,profile):
    """Use the same immutable artifact and experiment restrictions before and after startup."""
    require(set(profile)=={'model','operation'},'NOT_THIS_EXPERIMENT')
    key=(build['sha256'],profile['model'],profile['operation'])
    scopes={(WHEEL,'q4','admission'):REVIEWED,
            (WHEEL,'q4','admission-load'):LOAD_TARGETS,
            (WHEEL,'v41','admission'):REVIEWED-{SHARED},
            (QSA_WHEEL,'q4','admission'):frozenset({QSA_TARGET}),
            (CONTRACT_WHEEL,'q4','admission'):REVIEWED,
            (CONTRACT_WHEEL,'q4','admission-load'):LOAD_TARGETS,
            (CONTRACT_WHEEL,'v41','admission'):REVIEWED-{SHARED},
            (CONTRACT_WHEEL,'v41','multi'):REVIEWED,
            (CONTRACT_WHEEL,'v41','multi-load'):LOAD_TARGETS,
            (CONTRACT_WHEEL,'v41','multi-measure'):REVIEWED,
            (INDEX_WHEEL,'v41','multi-measure'):REVIEWED}
    for operation in ('roles','roles-measure'):
        scopes[ROLE_WHEEL,'q4',operation]=TEXT_NAMES
        scopes[ROLE_WHEEL,'v41',operation]=TEXT_NAMES-{CLIP}
    for model in ('q4','v41'):
        scopes[ROLE_WHEEL,model,'roles-load']=frozenset(ROLE_STRESS)
    scopes[ROLE_WHEEL,'v41','roles-long-load']=frozenset(ROLE_STRESS)
    for operation in ('roles-long','roles-long-measure'):
        scopes[ROLE_WHEEL,'v41',operation]=frozenset({CLIP})
    # Isolate the V4.1 SWA correction to the two rotary variants. The load
    # contrast keeps its norm predecessor on the same service.
    for operation in ('roles','roles-measure'):
        scopes[SWA_WHEEL,'v41',operation]=frozenset({'b3.row22.position_row_swap'})
    for operation in ('roles-long','roles-long-measure'):
        scopes[SWA_WHEEL,'v41',operation]=frozenset({CLIP})
    for operation in ('roles-load','roles-long-load'):
        scopes[SWA_WHEEL,'v41',operation]=frozenset(ROLE_STRESS)
    for operation in ('roles','roles-measure','roles-load'):
        scopes[RANGE_V41_WHEEL,'v41',operation]=frozenset({RANGE_NAME})
        scopes[RANGE_WHEEL,'q4',operation]=frozenset({RANGE_NAME})
        scopes[REPLAY_OUTPUT_WHEEL,'v41',operation]=frozenset({OUTPUT_NAME})
        scopes[REPLAY_WHEEL,'v41',operation]=frozenset(MOE_NAMES)
        scopes[ALIAS_WHEEL,'q4',operation]=frozenset({ALIAS_NAME})
        scopes[CACHE_WHEEL,'q4',operation]=frozenset(CACHE_NAMES)
        scopes[JOINT_WHEEL,'v41',operation]=frozenset(JOINT_NAMES)
        for family in ('q4','v41'):
            scopes[MASS_WHEEL,family,operation]=frozenset({MASS_NAME})
            scopes[DESTINATION_WHEEL,family,operation]=frozenset({DESTINATION_NAME})
            scopes[SAMPLING_WHEEL,family,operation]=frozenset({SAMPLING_NAME})
            scopes[OUTPUT_WHEEL,family,operation]=frozenset({OUTPUT_NAME})
            scopes[ORDER_WHEEL,family,operation]=frozenset({ORDER_NAME})
            scopes[VOCAB_WHEEL,family,operation]=frozenset({VOCAB_NAME})
            if operation=='roles' and family=='q4':
                scopes[VOCAB_REPLAY_WHEEL,family,operation]=frozenset({VOCAB_NAME})
            scopes[GATE_WHEEL,family,operation]=frozenset({GATE_NAME})
            scopes[TAIL_WHEEL,family,operation]=frozenset({TAIL_NAME})
            scopes[MOE_WHEEL,family,operation]=frozenset(MOE_NAMES)
            scopes[MLP_WHEEL,family,operation]=frozenset({MLP_NAME})
            scopes[KEY_WHEEL,family,operation]=frozenset(load_targets(KEY_WHEEL,family))
    for family in ('q4','v41'):
        scopes[ATTENTION_WHEEL,family,ATTENTION_RUNS[family]]=frozenset()
        for survey in SURVEY_BUILDS:
            scopes[survey,family,'roles-measure']=frozenset()
    # Replacement observer is V-only. A survey can never issue a scope.
    scopes[ATTENTION_FIX,'v41',ATTENTION_RUNS['v41']]=frozenset()
    require(key in scopes,'NOT_THIS_EXPERIMENT')
    return scopes[key]


# Independent commitment to the named provider files reviewed in both target
# images. A file count does not bind the patch, model or callable identities.
GDN_DIGEST='fb8defab0d8b40ea288733353695d67609d18e6ea2cab8efa268e4b0b8666a27'
GDN_CORE=dict(layer='vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn.QwenGatedDeltaNetAttention',
              patch='vllm_ascend.patch.worker.patch_qwen3_5',
              core='vllm_ascend.attention.gdn.AscendGatedDeltaNetAttention._forward_core')


def gdn_sources(files):
    return digest(json.dumps(files,sort_keys=True,separators=(',',':')).encode())==GDN_DIGEST


def alias_check(group,v41):
    require(not v41 and set(group)=={'0','1'},'ALIAS_MODEL')
    shared=group['0']
    for rank,entry in group.items():
        i=int(rank)
        require(entry.get('role')=='alias' and entry['site']=='language_model.model.layers.0.linear_attn'
                and entry['method']=='Q4Alias' and hex_id(entry['witness']),'ALIAS_SCOPE')
        dispatch=entry['dispatch']
        parts=dispatch['local']
        require(dispatch==shared['dispatch'] and dispatch['reader']=='causal_conv1d_update'
                and gdn_sources(dispatch['sources']) and dispatch.get('core')==GDN_CORE
                and dispatch['native']['sha256']=='768f1218bdd97207926363eeb0ce2573e789f6aa4f62ddc806d72fb78d3fbf04'
                and dispatch['kernel_width']==4 and len(parts)==3 and parts[0]==parts[1]
                and min(parts)>0 and sum(parts)==4096,'ALIAS_DISPATCH')
        obj=entry['replica']
        require(obj==shared['replica'] and obj['conv'][1:]==[3,4096]
                and obj['ssm'][1:]==[16,128,128] and obj['conv'][0]==obj['ssm'][0]>1
                and obj['conv_dtype']=='torch.bfloat16' and obj['ssm_dtype']=='torch.float32'
                and entry['ownership']==dict(layout='gdn_qkv_columns',
                    columns=[[i*d,(i+1)*d] for d in parts]),'ALIAS_LOCAL_LAYOUT')


CACHE_DEPS='d871d404808eaa76e7bdc7aa18ce18e8518e56da8e8d2bc9e1189779087dc01e'


def cache_check(group,v41):
    require(not v41 and set(group)=={'0','1'},'CACHE_MODEL')
    shared=group['0']
    for rank,entry in group.items():
        i=int(rank)
        require(entry.get('reason')=='ValueError SERVICE_READ_ONLY' and
                entry.get('role')=='main_cache' and entry.get('site')==Q4[2].rsplit('.',1)[0] and
                entry.get('method')=='QsaCache' and hex_id(entry['witness']),'CACHE_SCOPE')
        branch=entry['dispatch']
        require(branch==shared['dispatch'] and branch['consumer']=='generic_block_sparse_attention'
                and branch['qsa']==QSA_PATH and branch['hot'] is False
                and branch['parent_fused'] is False and branch['fuse_indexer'] is False
                and branch['page_size']==128 and branch['compress_ratio']==4
                and branch['writers']==['independent','lightning_v2']
                and digest(json.dumps(branch['cache_sources'],sort_keys=True,
                                      separators=(',',':')).encode())==CACHE_DEPS,'CACHE_BRANCH')
        obj=entry['replica']
        require(obj==shared['replica'] and obj['dtype']=='torch.bfloat16' and
                obj['shape'][1:]==[128,1,256] and obj['shape'][0]>1 and
                all(len(obj[k])==4 and obj[k][-1]==1 and obj[k][1]>=256 and
                    obj[k][0]>=128*obj[k][1] for k in ('key','value')) and
                entry['ownership']==dict(layout='q_k_heads',q=[8*i,8*(i+1)],kv=[i,i+1],dim=256),
                'CACHE_OWNERSHIP')


def joint_check(name,group):
    require(set(group)=={'0','1'} and name in (*JOINT_NAMES,TAIL_NAME),'SWA_GROUP')
    first=group['0']
    alias=name==ALIAS_NAME
    for r,entry in group.items():
        i=int(r)
        path='language_model.model.layers.0.self_attn'
        require(entry['reason']=='ValueError SERVICE_READ_ONLY' and
                entry.get('role')==('alias' if alias else 'main_cache') and
                entry['method']==('V41Alias' if alias else 'V41Cache') and
                entry['site']==path and hex_id(entry['witness']) and
                entry['ownership']==dict(layout='replicated_hidden',width=5120,
                                         reader_heads=[i*32,(i+1)*32]),'SWA_OWNER')
        branch=entry['dispatch']
        require(branch==first['dispatch'] and branch['name']==path+'.v41_attn' and
                branch['producer']=='kv_norm.forward' and branch['writer']=='inplace_partial_rotary_mul'
                and branch['publisher']=='npu_scatter_nd_update_sk'
                and branch['consumer']=='npu_sparse_flash_mla' and branch['overlap'] is True
                and branch['sequence_parallel'] is False and
                digest(json.dumps(branch['sources'],sort_keys=True,separators=(',',':')).encode())
                =='98cc0ca1e0bb297700d4c166db7ca63a5a40f946bd4edbc828bd6665aa70f63b',
                'SWA_CHAIN')
        if not alias:
            require(branch['joint_kv'] is True and branch['partial_slice']==[448,512]
                    and branch['replay'] is False,'SWA_JOINT_BRANCH')
        snapshot=entry['replica']
        require(snapshot==first['replica'] and snapshot['dtype']=='torch.bfloat16' and
                snapshot['geometry'][1:]==[128,1,512] and snapshot['geometry'][0]>8*16 and
                len(snapshot['tables'])==2 and all(hex_id(t['sha256']) and
                t['shape']==[1048576,1,1,64] and t['dtype']=='torch.float32'
                for t in snapshot['tables']),'SWA_REPLICA')


def mlp_check(group,v41):
    require(set(group)=={'0','1'},'MLP_GROUP')
    ref=group['0']
    width=5120 if v41 else 2048
    layer=0 if v41 else 3
    deps=({'vllm_ascend.models.deepseek_v41.model':'3575e46a01ab20d839aa7ac1272307dde89802a7e722b7dd55b35e8d2dad03b1'}
          if v41 else {
        'vllm.models.qwen4_exp.amd.model':'4c4b686cf97d2c5256a2305602d8b585a9f9b60e3a7eac6e0b7d91b2b3fb737e',
        'vllm_ascend.models.qwen4_exp.hc_fused':'ab26d8f3c0a3bdc68358ff683c7a84f090320118698324e259f8bf0322487c24',
        'vllm.model_executor.models.qwen3_next':'283ab0fae113d8521801ad8920138b6f91bc512d2f7ababfd84362136c139a7b'})
    dispatch=dict(sources=deps,consumer='npu_hc_post' if v41 else 'attn_hyper_connection',
                  readers=['hc_post'] if v41 else ['combine','combine_and_mix'],
                  producer='DeepseekV41MoE' if v41 else 'Qwen4ExpSparseMoeBlock',
                  layer=layer,sequence_parallel=False)
    for f in group.values():
        require(f.get('role')=='mlp_output' and f.get('method')==('V41MLP' if v41 else 'Q4MLP')
                and f.get('site')=='language_model.model.layers.'+str(layer)+'.mlp'
                and f.get('dispatch')==dispatch and f.get('ownership')==dict(layout='replicated_hidden',width=width,channels=4)
                and hex_id(f['witness']) and f['replica']==ref['replica']
                and hex_id(f['replica']['sha256']) and f['replica']['shape'][-1]==width,
                'MLP_SITE')


# Static commitments for these two blue copies only. Independently read from the
# archived framework manifests, including the selected dispatcher and gate files.
MOE_SOURCE_SETS={
    (False,'AscendFusedTopKRouter'):'b9f02451901d7c33c9a0b23bda73bf879c220de17dbdda89e513204e074dc5cf',
    (False,'AscendGroupedTopKRouter'):'c911faaab29d92d90c47b958f51464c6e867b9ac68fb8d3f034b7c470e1e556d',
    (True,'AscendFusedTopKRouter'):'c9042f205a9997c3e2fcdd104112ba578e03110734f67b803427aa55e77bce11',
    (True,'AscendGroupedTopKRouter'):'7f0db86b14e7c4a1196d0209edfcc791a5658c3e228942598eb467d5101f5ead',
}


def moe_domain(micro,membership=None):
    """Validate a captured, contiguous AllGather group. Never issues a trial grant."""
    n=384 if micro else 256
    if membership is None:
        # Two archived A2 profiles only. Larger groups require the actual identity and binding.
        return {r:([r*n//2,(r+1)*n//2] if micro else [0,n]) for r in (0,1)}
    require(set(membership)=={'tp','ep','ownership'},'MOE_GROUP_FIELDS')
    tp,ep=membership['tp'],membership['ep']
    require(type(tp) is list and type(ep) is list and len(tp) in (2,8) and
            all(type(r) is int and r>=0 for r in tp+ep) and len(set(tp))==len(tp)
            and (not ep or len(tp)==len(ep) and set(ep)==set(tp)),'MOE_GROUP_MEMBERS')
    bound=membership['ownership']
    require(type(bound) is dict and set(bound)=={str(r) for r in tp},'MOE_GROUP_BINDINGS')
    result={}
    for rank in tp:
        spec=bound[str(rank)]
        size=n//len(ep) if ep else n
        first=ep.index(rank)*size if ep else 0
        require(type(spec) is dict and type(spec.get('start')) is int and type(spec.get('end')) is int
                and spec==dict(layout='expert_range',start=first,end=first+size),'MOE_GROUP_OWNERSHIP')
        result[rank]=[first,first+size]
    return result


def moe_wave(reports,previous,*,micro,capacity,membership=None):
    """Join actual consumers after clean. A remote expert is not a local hit."""
    shards=moe_domain(micro,membership)
    require(set(reports)==set(previous)==set(shards) and all(type(r) is int for r in reports),
            'MOE_INCOMPLETE_TP2' if membership is None else 'MOE_INCOMPLETE_TP')
    n=384 if micro else 256
    proof={}
    domain={str(i) for i in range(n)}
    counters=('calls','changed','owned','already_zero')
    for rank,r in reports.items():
        old=previous[rank].get('routing',{})
        data=r['routing']
        status=r['attempts']
        extent=shards[rank]
        start,end=extent
        require(list(data['local'])==extent and (not old or list(old['local'])==extent) and hex_id(data['order_sha256'])
                and r['role']==('expert_capacity' if capacity else 'expert_routing')
                and r['reader']=='npu_moe_token_unpermute'
                and r['paths']=={'AllGatherCommImpl':data['calls']}
                and not any(r[k] for k in ('first_failure','missing','rejected'))
                and status['failed']==0 and data['changed']==status['hits']
                and status['hits']+status['skips']==data['calls']==status['consumed']==status['attempts']
                and all(type(data[k]) is int and data[k]>=old.get(k,0) for k in counters),
                'MOE_GROUP_CONSUMPTION')
        now,prior=data['eligible'],old.get('eligible',{})
        require(prior.keys()<=now.keys() and all(
            key in domain and type(v) is int and v>0 and v>=prior.get(key,0)
            for key,v in now.items()),'MOE_TARGET_COUNTS')
        diff={k:data[k]-old.get(k,0) for k in counters}
        delta={k:v-prior.get(k,0) for k,v in now.items() if v!=prior.get(k,0)}
        require(diff['calls']>0 and sum(delta.values())<=diff['calls']
                and data['order_sha256']!=old.get('order_sha256')
                and diff['owned']==sum(v for k,v in delta.items() if start<=int(k)<end),
                'MOE_GROUP_ORDER')
        if capacity:
            require(diff['owned']==diff['already_zero']+diff['changed'],'MOE_GROUP_OWNERS')
        else:
            require(not now and not data['owned'] and not data['already_zero'] and
                    diff['changed']<=diff['calls'],'MOE_GROUP_ROUTER')
        proof[rank]=dict(diff,eligible=delta,digest=data['order_sha256'])
    a=next(iter(proof.values()))
    require(all(a[k]==b[k] for b in proof.values() for k in ('digest','eligible','calls')),
            'MOE_LOGICAL_DRIFT')
    if all(bounds==[0,n] for bounds in shards.values()) or not capacity:
        require(all(a['changed']==b['changed'] for b in proof.values()),'MOE_REPLICATED_HIT')
    mutated=sum(v['changed'] for v in proof.values())
    return dict(verified=mutated>0,group_writes=mutated,by_rank=proof)


GATE_SOURCES={
    False:'a361f267e309afce1e43fe79fdabcbe84b72a852e7e4e80582632e303f67c645',
    True:'c8cf0ecd481ab92703a2970a0ec3a79accb6fb9e558f9eb6b520730904da4a2e',
}


def gate_check(group,v41):
    """Blue TP2 copies only. Do not infer the real group from the runner version."""
    require(set(group)=={'0','1'},'GATE_TRIAL_GROUP')
    plan=group['0']['dispatch']
    layer=2 if v41 else 3
    site=f'language_model.model.layers.{layer}.mlp.'+('shared_experts' if v41 else 'shared_expert')
    src=digest(json.dumps(plan['sources'],sort_keys=True,separators=(',',':')).encode())
    n=plan['gate_up_width']
    layout=plan['layout']
    require(src==GATE_SOURCES[v41] and plan['layer']==layer and
            plan['replay_start']==(3 if v41 else None) and
            plan['consumer']==('npu_dequant_swiglu_quant' if v41 else 'npu_swiglu') and
            plan['owner']=='AscendSharedExperts' and type(n) is int and n>0 and not n%2 and
            layout in ('TENSOR_PARALLEL','SHARED_EXPERT_DATA_PARALLEL_ONLY') and
            plan['path']==('A8_INT_FUSED' if v41 else 'LINEAR_WRAPPER'),'GATE_TRIAL_DISPATCH')
    hidden=5120 if v41 else 2048
    for r,entry in group.items():
        require(entry['role']=='shared_gate' and entry['method']==('V41Gate' if v41 else 'Q4Gate')
                and entry['site']==site and entry['dispatch']==plan and hex_id(entry['witness'])
                and entry['ownership']==dict(layout=layout,member=int(r),members=[0,1],paired_width=n)
                and entry['replica']==group['0']['replica'],'GATE_TRIAL_IDENTITY')
        parts=entry['operands']
        replica=parts if layout=='SHARED_EXPERT_DATA_PARALLEL_ONLY' else {
            k:dict(shape=t['shape'],dtype=t['dtype']) for k,t in parts.items()}
        require(replica==entry['replica'] and all(hex_id(t['sha256']) for t in parts.values()),
                'GATE_TRIAL_TENSORS')
        for layer_name,out_size,in_size in (('gate_up_proj',n,hidden),('down_proj',hidden,n//2)):
            w=parts[layer_name+'.weight']
            require(w['shape'] in ([in_size,out_size],[out_size,in_size]) and
                    w['dtype']==('torch.int8' if v41 else 'torch.bfloat16'),'GATE_TRIAL_WEIGHT')
        if v41:
            for k,size in (('gate_up_proj.weight_scale_fp32',n),('down_proj.weight_scale',hidden)):
                require(parts[k]['shape'] in ([size],[size,1],[1,size])
                        and parts[k]['dtype'] in ('torch.float32','torch.bfloat16'),
                        'GATE_TRIAL_SCALE')


def gate_wave(reports, previous, *, micro, members=(0,1)):
    """Check the exact token slice of every shared expert in an independent wave."""
    require(len(set(members))==len(members)>0 and
            set(reports)==set(previous)==set(members) and all(type(i) is int for i in members),
            'GATE_GROUP')
    result={}
    n=len(members)
    common=None
    expected_path='A8_INT_FUSED' if micro else 'LINEAR_WRAPPER'
    reader='npu_dequant_swiglu_quant' if micro else 'npu_swiglu'
    fields=('valid','changed','parts','empty')
    counters=('attempts','consumed','hits','skips')
    def status(r, member):
        if not r:
            return [0]*n,dict.fromkeys(fields+counters,0)
        t=r['gate']
        require(r['role']=='shared_gate' and r['mode']=='gate_precision' and r['gain']==1
                and r['path']==expected_path and r['reader']==reader and r['tp']==n
                and r['layout'] in ('TENSOR_PARALLEL','SHARED_EXPERT_DATA_PARALLEL_ONLY')
                and r['member']==member and hex_id(r['membership_sha256']), 'GATE_BINDING')
        a=r['attempts']
        skip=r['skipped']
        require(not (r['first_failure'] or r['missing'] or r['rejected'] or a['failed'])
                and set(skip)<={'EMPTY_SHARD','NO_OPERAND_CHANGE'} and sum(skip.values())==a['skips']
                and skip.get('EMPTY_SHARD',0)==t['empty'] and r['readers']==t['parts'],
                'GATE_READER_STATS')
        values={**{k:t[k] for k in fields},**{k:a[k] for k in counters}}
        require(len(t['expected'])==n and t['expected'][member]==t['valid']
                and all(type(x) is int and x>=0 for x in (*t['expected'],*values.values())),
                'GATE_COUNTERS')
        return t['expected'],values
    for member,rank in enumerate(members):
        r,old=reports[rank],previous[rank]
        require(r and (not old or old['layout']==r['layout']), 'GATE_DRIFT')
        target,now=status(r,member)
        prior,then=status(old,member)
        d={k:v-then[k] for k,v in now.items()}
        active=d['attempts']-d['empty']
        require(all(v>=0 for v in d.values()) and d['attempts']==d['consumed']==d['hits']+d['skips']>0
                and d['hits']<=active<=d['parts']<=d['valid']
                and d['hits']<=d['changed']<=d['valid']
                and bool(d['changed'])==bool(d['hits']) and bool(active)==bool(d['valid']),
                'GATE_DELTA')
        signature=(r['layout'],target,prior,r['membership_sha256'],d['attempts'])
        require(common is None or signature==common, 'GATE_ROWS_DISAGREE')
        common=signature
        result[rank]=d
    if common[0]=='TENSOR_PARALLEL':
        require(len({r['valid'] for r in result.values()})==1,'GATE_REPLICATED_ROWS')
    require(any(v['valid'] for v in result.values()),'GATE_PADDING_ONLY')
    return dict(verified=all(v['hits'] or not v['valid'] for v in result.values()),by_rank=result)


def moe_check(name,group,v41,*,artifact=None):
    require(name in MOE_NAMES and set(group)=={'0','1'},'MOE_GROUP')
    ref=group['0']
    width,n,k,layer=(5120,384,6,3) if v41 else (2048,256,8,0)
    role='expert_capacity' if name==MOE_NAMES[0] else 'expert_routing'
    plan=ref['dispatch']
    if artifact==REPLAY_WHEEL:
        # This local lab micro has four logical layers. Its last KV source is 2.
        require(v41 and plan.get('selection')==dict(axis='uncompressed',stop=3,replay=True),
                'MOE_UNREVIEWED_DOMAIN')
        layer=2
    else:
        require('selection' not in plan,'MOE_UNREVIEWED_DOMAIN')
    source=digest(json.dumps(plan['sources'],sort_keys=True,separators=(',',':')).encode())
    require(source==MOE_SOURCE_SETS.get((v41,plan['selector'])) and
            plan['quantization']=='AscendW4A8DynamicFusedMoEMethod' and
            plan['required_dispatch']=='TokenDispatcherWithAllGather' and
            plan['consumer']=='npu_moe_token_unpermute' and
            (plan['width'],plan['experts'],plan['routed'],plan['shared'],plan['ep_size'])
            ==(width,n,k,0,2 if v41 else 1) and type(plan['internal']) is bool
            and (v41 or plan['internal']),'MOE_DISPATCH')
    operands=ref['replica']
    expected={'weight':[n,width]}
    if v41:
        expected['e_score_correction_bias']=[n]
    if 'weight_fp32' in operands:
        expected['weight_fp32']=[n,width]
    require(set(operands)==set(expected) and all(
        obj['shape']==expected[key] and hex_id(obj['sha256']) and
        obj['dtype'] in (('torch.bfloat16','torch.float32') if key=='weight' else ('torch.float32',))
        for key,obj in operands.items()),'MOE_OPERANDS')
    for rank,f in group.items():
        start=int(rank)*(n//2) if v41 else 0
        require(f['site']==f'language_model.model.layers.{layer}.mlp' and f.get('role')==role and
                f['method']==('V41MoE' if v41 else 'Q4MoE') and hex_id(f['witness']) and
                f['dispatch']==plan and f['replica']==operands and
                f['ownership']==dict(layout='expert_range',start=start,end=start+(n//2 if v41 else n)),
                'MOE_SITE')


def text_check(name,group,v41,*,artifact=None):
    if name==MASS_NAME:
        require(artifact==MASS_WHEEL,'KEY_MASS_UNREVIEWED_WHEEL')
        return mass_checks().site_check(group,v41)
    if name==DESTINATION_NAME:
        require(artifact==DESTINATION_WHEEL,'DESTINATION_UNREVIEWED_WHEEL')
        return destination_checks().site_check(group,v41)
    if name==RANGE_NAME:
        require(artifact==(RANGE_V41_WHEEL if v41 else RANGE_WHEEL),'RANGE_UNREVIEWED_WHEEL')
        return range_checks(v41).site_check(group,v41)
    if name==SAMPLING_NAME:
        require(artifact==SAMPLING_WHEEL,'SAMPLING_UNREVIEWED_WHEEL')
        return sampling_checks().site_check(group,v41)
    if name==OUTPUT_NAME:
        require(artifact in OUTPUT_BUILDS and (artifact==OUTPUT_WHEEL or v41),'OUTPUT_UNREVIEWED_WHEEL')
        if artifact==REPLAY_OUTPUT_WHEEL:
            require(all(v['dispatch'].get('replay_source') ==
                        'language_model.model.layers.0.mlp.shared_experts.down_proj'
                        for v in group.values()),'OUTPUT_REPLAY_SOURCE')
        return output_checks().site_check(group,v41)
    if name==ORDER_NAME:
        require(artifact==ORDER_WHEEL,'ORDER_UNREVIEWED_WHEEL')
        return reduction_checks().site_check(group,v41)
    if name==VOCAB_NAME:
        require(artifact in (VOCAB_WHEEL,VOCAB_REPLAY_WHEEL),'VOCAB_UNREVIEWED_WHEEL')
        from vocabulary_trial75 import site_check
        return site_check(group,v41)
    if name==GATE_NAME:
        require(artifact==GATE_WHEEL,'GATE_UNREVIEWED_WHEEL')
        return gate_check(group,v41)
    if name in MOE_NAMES:
        return moe_check(name,group,v41,artifact=artifact)
    if name==MLP_NAME:
        return mlp_check(group,v41)
    if name==TAIL_NAME:
        return joint_check(name,group) if v41 else cache_check(group,v41)
    if v41 and name in JOINT_NAMES:
        return joint_check(name,group)
    if name in CACHE_NAMES:
        return cache_check(group,v41)
    if name==ALIAS_NAME:
        return alias_check(group,v41)
    norm=name in NORM_NAMES
    role='norm' if norm else 'rotary'
    if v41:
        method='V41Norm' if norm else 'V41Rotary'
        site='language_model.model.layers.0.'+('input_layernorm' if norm else 'self_attn')
        reader='dsa_v41_forward' if norm else 'npu_sparse_flash_mla'
    else:
        method='Q4Text'
        site=Q4[2].rsplit('.',1)[0]+('.q_norm' if norm else '.rotary_emb')
        reader='rotary_emb.forward' if norm else '_forward_prepared'
    first=group['0']
    for rank,f in group.items():
        i=int(rank)
        expected=(dict(layout='replicated_hidden',width=5120,reader_heads=[i*32,(i+1)*32])
                  if v41 else dict(layout='q_k_heads',q=[i*8,(i+1)*8],kv=[i,i+1],dim=256))
        require(f.get('reason')=='ValueError SERVICE_READ_ONLY' and f.get('site')==site and
                f.get('role')==role and f.get('method')==method and f.get('ownership')==expected and
                hex_id(f.get('witness')),'TEXT_SITE:'+name+':'+str(f.get('reason'))[:130])
        branch=f['dispatch']
        require(branch==first['dispatch'] and branch['consumer']==reader and
                len(branch['sources'])>=4 and all(hex_id(h) for h in branch['sources'].values()),
                'TEXT_READER')
        replica=f['replica']
        require(replica and replica==first['replica'],'TEXT_REPLICA')
        if v41:
            require(type(branch['overlap']) is bool and type(branch['sequence_parallel']) is bool
                    and branch['name'] and (not norm or not branch['sequence_parallel']),'TEXT_V41_BRANCH')
        else:
            require(branch['qsa']==QSA_PATH and type(branch['hot']) is bool and
                    branch['parent_fused'] is False,'TEXT_Q4_BRANCH')
        if norm:
            require(replica['shape']==[5120 if v41 else 256] and replica['dtype']=='torch.bfloat16'
                    and 0<replica['epsilon']<1 and hex_id(replica['sha256']),'TEXT_NORM')
        elif v41:
            require(replica['geometry'][1:]==[128,1,512] and replica['dtype']=='torch.bfloat16'
                    and len(replica['tables'])==2 and all(hex_id(t['sha256']) for t in replica['tables']),
                    'TEXT_SWA')
        else:
            require(replica['shape'][-1]==64 and hex_id(replica['sha256']),'TEXT_TABLE')


def plan(discovery,begin,build,profile):
    scope=reviewed_scope(build,profile)
    v41=profile['model']=='v41'
    text=profile['operation'] in TEXT_OPS
    long_case=profile['operation'] in ('roles-long','roles-long-measure','roles-long-load')
    multi=v41 and (text or profile['operation'] in ('multi','multi-measure','multi-load'))
    measured=profile['operation'] in ('multi-measure','roles-measure','roles-long-measure')
    check_reader=not v41 and build['sha256'] in (QSA_WHEEL,CONTRACT_WHEEL)
    pin,model,site=V41 if v41 else Q4
    require(begin['image']==pin and begin['model']==model and begin['devices_used'] is True and
            begin['phase']=='RUNNING' and begin['qualification_granted'] is False,'ISOLATED_SCOPE')
    require(discovery['exit_code']==0 and discovery['active_key'] is None and
            not discovery['qualification_granted'] and not discovery['inflight'],'DISCOVERY_IDLE')
    rows=discovery['identity']
    require([r['rank'] for r in rows]==[0,1] and len({r['boot'] for r in rows})==2,'EXPECTED_TP2')
    for r in rows:
        require(r['tp']==[0,1] and r['ep']==([0,1] if v41 else None)
                and r['profile']==('v41-tp2-ep2' if v41 else 'q4-tp2') and r['plugin']
                and r['eager'] and r['measure'] is measured and r['hardware']=='Ascend910B4'
                and r['capacity']==(1 if v41 and not multi else 8) and r['async_scheduling']==(not v41)
                and r['prefix']==(not v41) and hex_id(r['boot'],32),'UNREVIEWED_GROUP')
        if text or build['sha256']==INDEX_WHEEL:
            runtime=r['runtime']
            limit=2048 if v41 and not long_case else 8192
            require(runtime['max_model_len']==runtime['max_batched_tokens']==limit and
                    runtime['runner']==('v1' if v41 else 'v2') and
                    runtime['model_role']==('index_query' if v41 else 'qkv'),'TEXT_RUNTIME')
    boots={str(r['rank']):r['boot'] for r in rows}
    require(set(discovery['sites'])==catalogue(build),'UNREVIEWED_CONTRACT')
    targets={}
    for name,s in discovery['sites'].items():
        group=s['discovery']
        require(set(group)==set(boots) and 'reason' in s,'MISSING_DISCOVERY')
        if text:
            require(all('permit' not in f and f.get('reason') for f in group.values()),'PREMATURE_PERMIT')
            if name not in scope:
                continue
            if any(f['reason']!='ValueError SERVICE_READ_ONLY' for f in group.values()):
                # An unavailable role cannot grant itself or disqualify any independent role.
                continue
            text_check(name,group,v41,artifact=build['sha256'])
            targets[name]={k:f['witness'] for k,f in group.items()}
            continue
        if build['sha256']==INDEX_WHEEL and name not in scope:
            require(all('permit' not in f and f.get('reason') for f in group.values()),'UNSCOPED_INDEX')
            continue
        if name==SHARED and v41 and not multi:
            require(all('SERVICE_SINGLE_SEQUENCE' in f['reason'] for f in group.values()),'EXPECTED_LIMIT')
            continue
        for rank,f in group.items():
            i=int(rank)
            expected=(dict(layout='replicated',heads=[0,32]) if v41 else
                      dict(layout='q_gate_k_v',q=[i*8,(i+1)*8],kv=[i,i+1],columns=[4096,256,256]))
            require(f.get('site')==site and f.get('reason')=='ValueError SERVICE_READ_ONLY'
                    and f.get('ownership')==expected and f.get('method')==('SqueezeV1' if v41 else 'SqueezeV2')
                    and hex_id(f.get('witness')),'UNREVIEWED_SITE:'+name+':'+str(f.get('reason'))[:140])
        if v41:
            require(group['0']['replica']==group['1']['replica'] and group['0']['replica'],'REPLICA_DRIFT')
        if check_reader and name==QSA_TARGET:
            first=group['0'].get('dispatch')
            require(first and first==group['1'].get('dispatch') and
                    first['adapter']=='qsa-input.1' and first['qsa']==QSA_PATH and
                    first['branch']=='direct_apply' and first['fused'] is False and
                    first['index']==site.rsplit('.',1)[0]+'.indexer.index_qk_proj' and
                    type(first['hot']) is bool and type(first['shared_eligible']) is bool, 'QSA_SCOPE')
        if name in scope:
            targets[name]={k:f['witness'] for k,f in group.items()}
    if text and not profile['operation'].endswith('-load'):
        require(targets and set(targets)<=scope,'NO_ELIGIBLE_TEXT_SITE')
    else:
        require(set(targets)==scope,'INCOMPLETE_REVIEWED_SCOPE')
    return dict(boots=boots,targets=targets,scope='isolated-development',expires=int(time.time())+3500)


def stage(doc):
    require(os.environ.get('DCAT_SERVICE_TRIAL_FILE')==str(PERMIT)
            and not PERMIT.is_symlink() and not PERMIT.exists(),'ISOLATED_FILE')
    raw=json.dumps(doc,sort_keys=True).encode()
    with os.fdopen(os.open(PERMIT,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o400),'wb') as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    return digest(raw)


def revoke(expected):
    require(PERMIT.is_file() and not PERMIT.is_symlink() and
            digest(PERMIT.read_bytes())==expected,'CHANGED_TRIAL_FILE')
    PERMIT.unlink()


def authorize(trial,session,check_session,software_sha):
    read=lambda p:json.loads(Path(p).read_bytes())
    build=read('/trial/build.json')
    require(digest((Path('/trial')/build['wheel']).read_bytes())==build['sha256']
            and build['sha256'] in (WHEEL,QSA_WHEEL,CONTRACT_WHEEL,INDEX_WHEEL,*ROLE_BUILDS),'WHEEL')
    if build['sha256']==INDEX_WHEEL:
        from index_run52 import verify_plan
        require(trial.INDEX_TRACE and trial.MEASURE and trial.V41 and trial.MULTI,'INDEX_PROFILE')
        verify_plan(read('/trial/index-protocol.json'),build,model='v41',operation=trial.OPERATION,
                    flag=os.environ.get('DCAT_SERVICE_INDEX_TRACE'))
        first=trial.status()
        require(check_session(first)==session and not first['inflight'] and first['active_key'] is None and
                all(r['ok'] and r['value']['trace']==dict(calls=0,written=0,bytes=0,failed=None)
                    for r in first['ranks']),'INDEX_INITIAL')
    discovery=trial.command('read-only','list fault')
    require(check_session(discovery)==session and
            all(x['software']['sha256']==software_sha for x in discovery['identity']),'WORKER_IDENTITY')
    doc=plan(discovery,read('/evidence/begin.json'),build,read('/trial/profile.json'))
    if build['sha256']==INDEX_WHEEL:
        from index_run52 import constrain
        doc=constrain(doc,read('/trial/index-protocol.json'))
    permit=stage(doc)
    listing=trial.command('initial','list fault')
    require(check_session(listing)==session and
            all(listing['sites'][k].get('permit')==permit for k in doc['targets']),'TRIAL_VISIBILITY')
    require(all('permit' not in entry and 'reason' in entry for name,entry in listing['sites'].items()
                if name not in doc['targets']),'UNEXPECTED_TRIAL_VISIBILITY')
    trial.save('scoped-trial',dict(permit=permit,targets=sorted(doc['targets']),id=session,
                                 expires=doc['expires'],qualification_granted=False))
    return listing
