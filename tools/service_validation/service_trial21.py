"""Read-only trial scope and receipt checks. No permit writer or service launcher."""
import json
import hashlib
from pathlib import Path

WHEEL='38d1a5c668280a45f3b9f8bd865415cdb68054fa802167e2796e77da12cbd611'
PERMIT=Path('/tmp/dcatpfi/projection-trial.json')
Q4=('sha256:0e8b443dc96e2b6e66180ee657e735240356a9bbb64b6362644cfa2d599ea7e7',
    'cac49aa8fbd2fbfb520a6346bba150b469100e5261bd783b82bff72afeae3e3d',
    'language_model.model.layers.3.self_attn.qkv_proj')
QSA_WHEEL='f7bcbe2ed9c78941a661cc0ac6de1d713cf11eee3871faffaa5d952e18369ffb'
CONTRACT_WHEEL='284f059d271b746454657a7b494965e00e28371ecf11c949209cc152a84ed3cb'
ROLE_WHEEL='2b4f499dca81c35227c718e7c157a9a00586bbf7e6624d867cad345fd53bef5c'
SWA_WHEEL='6a46e9a65f52baa0e276ff0cd6ac7c999af321c3c8b5e1c05d3cbfd832b0ec5a'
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
SURVEY_WHEEL='ff4d117e4f1751be7c9f72d70c8414e121e6e8afa4d8a2f90278d4decc95184d'
CONTROL_WHEEL='34264e4f8efdca30acea8a7b195644e50148868865ee826c9f25dde008bdc47f'
SURVEY_BUILDS=(SURVEY_WHEEL,CONTROL_WHEEL)
ATTENTION_WHEEL='352e97fef6d90a8ed56ea9e71d7114ae46f540ccd847fa1434df7f793041f262'
ATTENTION_FIX='638f0a6cac19bf969aacf2e5723d90789108fb478c86535f0b803762273ee8a7'
ATTENTION_BUILDS=(ATTENTION_WHEEL,ATTENTION_FIX)
VISUAL_WHEEL='51aa94660604f645c2d5ec589deb281ae66fb4f7efb67f406730fc4df9938a97'
VISUAL_NAMES=frozenset(('b3.row16.visual_compute_precision','b3.row17.spatial_padding',
                        'b3.row32.visual_input_quant','b3.row20.visual_operand_quant','b3.row20.image_previous'))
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
NORM_NAMES=frozenset(('b3.row18.norm_output','b3.row30.norm_variance_over','b3.row30.norm_variance_under'))
CLIP='b3.row6.position_clip'
TEXT_NAMES=NORM_NAMES|{'b3.row22.position_row_swap',CLIP}
ROLE_STRESS=('b3.row30.norm_variance_over','b3.row22.position_row_swap')
QSA_TARGET='b3.row20.input_buffer_swap'
SHARED='b3.row10.batch_scale_crowding'
LOAD_TARGETS=frozenset((SHARED,'b3.row10.scale_overestimate','b3.row21.weight_scale_corruption'))
REVIEWED=frozenset((SHARED,'b3.row20.input_buffer_swap','b3.row11.activation_requant',
                    'b3.row37.rounding_bias','b3.row9.quant_saturation','b3.row10.scale_overestimate',
                    'b3.row31.scale_transfer_corruption','b3.row2.weight_requant',
                    'b3.row21.weight_scale_corruption'))
GATE_SOURCES={
    False:'a361f267e309afce1e43fe79fdabcbe84b72a852e7e4e80582632e303f67c645',
    True:'c8cf0ecd481ab92703a2970a0ec3a79accb6fb9e558f9eb6b520730904da4a2e',
}


def _provider(name, expected, reason):
    """Read the same sibling in package mode and in an isolated flat bundle."""
    from importlib.util import module_from_spec, spec_from_file_location
    source = Path(__file__).with_name(name + '.py')
    qualified = f'{__package__}.{name}' if __package__ else name
    spec = spec_from_file_location(qualified, source)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    require(module.NAME == expected, reason)
    return module


def sampling_checks():
    return _provider('sampling', SAMPLING_NAME, 'SAMPLING_REVIEW_PROVIDER')


def output_checks():
    return _provider('nonfinite', OUTPUT_NAME, 'OUTPUT_REVIEW_PROVIDER')


def reduction_checks():
    return _provider('reduction', ORDER_NAME, 'ORDER_REVIEW_PROVIDER')


def mass_checks():
    return _provider('replay_evidence', MASS_NAME, 'KEY_MASS_REVIEW_PROVIDER')


def attention_checks(role):
    require(role in ('attention_key_mass','residual_destination'),'ATTENTION_CHECKS')
    return mass_checks() if role=='attention_key_mass' else destination_checks()


def destination_checks():
    return _provider('destination_evidence', DESTINATION_NAME, 'DESTINATION_REVIEW_PROVIDER')


def range_checks(micro=False):
    return _provider('range_v41' if micro else 'range_evidence', RANGE_NAME,
                     'RANGE_REVIEW_PROVIDER')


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


def protocol(paired):
    if paired:
        return dict(wheel=INDEX_WHEEL,targets=[SHARED],series='shared-prefill-v1')
    return dict(wheel=INDEX_WHEEL,targets=sorted(REVIEWED))


def validate_trial_build():
    read=lambda p:json.loads(Path(p).read_bytes())
    build=read('/trial/build.json')
    require(digest((Path('/trial')/build['wheel']).read_bytes())==build['sha256']
            and build['sha256'] in (WHEEL,QSA_WHEEL,CONTRACT_WHEEL,INDEX_WHEEL,*ROLE_BUILDS),'WHEEL')
    return build
