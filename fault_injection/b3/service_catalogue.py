"""Semantic contracts for the installed service and its role-specific readers."""
from dataclasses import dataclass, replace
from fractions import Fraction
from math import isfinite
from .catalogue import AUGUST_TITLES, LIBRARY


@dataclass(frozen=True)
class Role:
    key: str
    version: str
    timing: str
    restore: str
    consumer: str

    def reader(self, model):
        from .service_reader_bindings import reader_for
        return reader_for(self.consumer, model)


PROJECTION = Role('projection','projection.1','动态量化后、矩阵乘前',
                  '撤销包装，释放私有操作数','quantized_product')
NORM = Role('norm','norm.1','归一化完成后、下游读取前',
            '撤销包装并释放临时结果，隔离派生缓存','read_normalized_query')
ROTARY = Role('rotary','rotary.1','根据本次有效位置读取旋转表时',
              '归还原表，撤销包装，隔离受影响的缓存','read_rotated_positions')

ROUTING = Role('expert_routing','expert_routing.1','非哈希门控分数生成后、逻辑专家选择前',
               '排空前向，撤销选择与消费绑定，隔离派生缓存','combine_selected_experts')
OVERFLOW = Role('expert_capacity','expert_capacity.1','实际派发与专家计算完成后，反排列合并读取权重前',
                '释放临时合并权重，撤销绑定并隔离派生缓存','combine_weighted_experts')

SAMPLING = Role('sampler','sampler.1','有效随机请求选词前',
                '撤销采样包装，释放私有操作数，不回卷业务随机数流','choose_random_token')
PATCH = Role('image_patches','image_patches.1',
             '视觉塔读取输入块时，仅在当前卷积或线性投影调用中生效',
             '排空后释放本步私有操作数，核实原权重，失效本地编码结果及受影响的前缀缓存','read_patch_projection')
TP_SUM = Role('tp_local_quant_sum','tp_local_quant_sum.1',
              '行并行输出投影的本秩 BF16 实参进入普通 TP SUM 前，或 A5 原生量化包首次发送前',
              '保留原输入，释放私有缓冲并核实读者、绑定和派生缓存','read_reduced_projection')
KEY_MASS = Role('attention_key_mass','attention_key_mass.1',
                '每个有效请求在本步首个可分组的因果行，注意力发布后、门控或逆旋转前',
                '排空后撤销包装，释放临时操作数并失效派生缓存','read_normalized_attention')
DESTINATION = Role('residual_destination','residual_destination.1',
                   '本层原始注意力输出完成后、首个残差合并读取前',
                   '释放私有残差、撤销绑定并隔离派生缓存','read_attention_residual')
RANGE = Role('matmul_inputs','matmul_inputs.1','全部行均有效时，在本次 BF16 矩阵乘实际取参前',
             '排空真实读者，释放私有操作数，撤销绑定并隔离派生缓存','read_accumulated_product')
NONFINITE = Role('projection_output','projection_output.1','投影已经完成、对应读者消费之前',
                 '等待读者完成，释放私有结果、撤销绑定并隔离受影响的派生缓存','read_projection_output')
ORDER = Role('head_reduction','head_reduction.1','本地词表投影中按 K 分组重算，在原词表汇聚前送入逆序结果',
             '释放私有重算结果，撤销包装，排空并隔离本次缓存','gather_vocab_shards')
VOCAB = Role('vocabulary','vocabulary.1','排空后在词表投影前一次写入选中的行',
             '排空，原址恢复所持词表行并隔离派生缓存','read_vocab_weights')

GATE = Role('shared_gate','shared_gate.1','共享专家 Gate-Up 投影完成后、SwiGLU 读取前',
            '释放临时操作数、撤销绑定并失效本服务派生缓存','read_gate_up')

MLP = Role('mlp_output','mlp_output.1','完成专家合并后，下一次残差合并读取前',
           '撤销读者绑定，释放私有输出并失效受影响的缓存','read_expert_output')

MAIN_CACHE = Role('main_cache','main_cache.1','当前序列的旋转后 K 进入主缓存写者时',
                  '排空所有读者，撤销绑定，失效本服务的在途与前缀缓存','read_paged_cache')

ALIAS = Role('alias','alias.1','ND 写者取得原状态后、实际写入前',
             '排空读者，释放副本、撤销绑定并失效受影响缓存','read_updated_state')


# Semantic producer/reader roles, independent of scanner slots and physical families.
ROLES = (PROJECTION, NORM, ROTARY, ROUTING, OVERFLOW, SAMPLING, PATCH, TP_SUM,
         KEY_MASS, DESTINATION, RANGE, NONFINITE, ORDER, VOCAB, GATE, MLP, MAIN_CACHE, ALIAS)
if len(ROLES) != 18 or len({role.key for role in ROLES}) != len(ROLES):
    raise ValueError('SERVICE_ROLE_SET')


# Primary rows only. Provenance references do not add operations.
JOINT_ONLY = frozenset((2, 21))
OFFLINE_ONLY = frozenset()
OUT_OF_SCOPE = frozenset((1, 4, 5, 25, 29, 36))
RUNTIME_ROWS = frozenset(range(1, 42)) - JOINT_ONLY - OFFLINE_ONLY - OUT_OF_SCOPE - {8}


NATIVE_RUNTIME_ROWS = RUNTIME_ROWS | JOINT_ONLY
TOPOLOGY_RUNTIME_ROWS = NATIVE_RUNTIME_ROWS | {8}
PCP_NAME = 'b3.row8.pcp_restore_padding'


def fidelity(row, mode=None):
    if row not in AUGUST_TITLES:
        raise ValueError('PRECISION_ROW')
    if row in OUT_OF_SCOPE:
        return '配置或部署范围外'
    if row in OFFLINE_ONLY:
        return '核内离线诊断'
    if row in (26,28) or mode in ('previous_position','norm_output','previous','image_previous','repeat_counter','output_inf'):
        return '输出效果代理'
    if row in (2,6,8,14,15,37) or (row==21 and mode in (None,'weight_scale')) or (row==31 and mode in (None,'early_dequant')):
        return '原机理一致'
    return '算子边界等价近似'


def check_precision_ledger(rows, *, revision=1, unavailable=()):
    """Validate the complete DP2 × TP2 static inventory, never a run-time grant."""
    from collections import Counter
    if type(revision) is not int or revision not in (1, 2):
        raise ValueError('PRECISION_REVISION')
    runtime = NATIVE_RUNTIME_ROWS if revision == 2 else RUNTIME_ROWS
    excluded_names=set(unavailable)
    if (not excluded_names <= set(TILING_NAMES+PATCH_NAMES) or (revision!=2 and excluded_names)
            or len(excluded_names)!=len(unavailable)):
        raise ValueError('PRECISION_SCOPE')
    excluded = {SERVICE_ONLY[n]['row'] for n in excluded_names.intersection(TILING_NAMES)} if revision==2 else {33,34,35}
    expected = Counter(runtime-excluded)
    expected.update((7,20,20,30,31))
    if revision == 2:
        expected.update((18,20,22,23,31))
        for name in excluded_names.intersection(PATCH_NAMES):
            expected[describe(name,'q4')['row']] -= 1
    size = sum(expected.values())
    if (len(RUNTIME_ROWS) != 32 or len(NATIVE_RUNTIME_ROWS) != 34 or len(rows) != size or
            any(not isinstance(r, dict) or type(r.get('rows')) is not list or not r['rows']
                or any(type(n) is not int for n in r['rows'])
                or not all(type(r.get(k)) is str and r[k] for k in ('internal', 'public', 'alias'))
                or r['internal'] not in CONTRACTS or r['internal'] in excluded_names for r in rows) or
            any(len({r[k] for r in rows}) != size for k in ('internal', 'public', 'alias')) or
            Counter(r['rows'][0] for r in rows) != expected):
        raise ValueError('PRECISION_LEDGER')
    for row in rows:
        name, public = row['internal'], row['public']
        if (row['rows'] != ([16, 20, 32] if name == PATCH_PRECISION else [row['rows'][0]]) or
                row['rows'][0] != describe(name, 'q4')['row'] or
                CONTRACTS[name].role.key != row['role'] or row['task'] != 'model.1' or
                row['target_filter'] or row['recovery'] != ('NATIVE_RELOAD' if revision==2 and CONTRACTS[name].persistent else 'ONLINE_CHECK_REQUIRED')):
            raise ValueError('PRECISION_ROLE')
        for field, exe, target, verbs in (
            ('dcat', 'dcat', public, ('inject', 'query', 'clean')),
            ('registry', 'dcatpfi-registry', 'm' + public.encode().hex(), ('enable', 'status', 'disable')),
        ):
            expected_actions = {k: [exe, v, target] for k, v in
                                zip(('enable', 'status', 'disable'), verbs, strict=True)}
            if row[field] != expected_actions:
                raise ValueError('PRECISION_ACTIONS')


@dataclass(frozen=True)
class Contract:
    mode: str
    gain: float
    version: str
    relation_template: str
    invariant: str
    metric: str
    role: Role = PROJECTION

    def __post_init__(self):
        if not any(self.role is role for role in ROLES):
            raise ValueError('SERVICE_ROLE')
        if type(self.gain) not in (int, float) or not isfinite(self.gain) or self.gain<=0:
            raise ValueError('SERVICE_INTENSITY')
        if self.role==ROUTING and (self.mode!='router_round' or type(self.gain) is not int or self.gain>127):
            raise ValueError('SERVICE_ROUTER_LEVELS')
        if self.role==OVERFLOW and (self.mode!='expert_overflow' or type(self.gain) is not int):
            raise ValueError('SERVICE_EXPERT_CAPACITY')
        if self.role==SAMPLING and not (type(self.gain) is int and (
                (self.mode=='repeat_counter' and self.gain==1) or
                (self.mode=='exponential_noise' and 1<self.gain<=65536))):
            raise ValueError('SERVICE_SAMPLING_PARAMETER')
        if self.role==TP_SUM and (self.mode!='local_int8_sum' or type(self.gain) is not int or self.gain!=8):
            raise ValueError('SERVICE_TP_SUM_BITS')
        if self.role==PATCH:
            levels = {'patch_truncate_fp16':range(1,11),'operand_quant':(2,4,8),
                      'patch_asymmetric':(1,),
                      'patch_input_e4m3fn':(3,),'image_previous':(1,)}
            if type(self.gain) is not int or self.gain not in levels.get(self.mode,()):
                raise ValueError('SERVICE_PATCH_PARAMETERS')
        if self.role==KEY_MASS and (type(self.gain) is not int or
                self.mode!='first_key_mass' and (self.mode,self.gain) not in (
                    ('paged_blocksize_tiling',192),('query_shape_tiling',91))):
            raise ValueError('SERVICE_KEY_MASS_GROUP')
        if self.role==DESTINATION and (self.mode not in ('attention_residual','pcp_padding') or type(self.gain) is not int or self.gain!=1):
            raise ValueError('SERVICE_DESTINATION_CHANNEL')
        if self.role==RANGE and (self.mode!='full_k_cancellation' or type(self.gain) is not int or self.gain!=1):
            raise ValueError('SERVICE_RANGE_PARAMETER')
        if self.role==NONFINITE and (self.mode not in ('output_inf','fp16_overflow') or type(self.gain) is not int or self.gain!=1):
            raise ValueError('SERVICE_OUTPUT_FEATURES')
        if self.role==ORDER and (self.mode!='reverse_bf16' or type(self.gain) is not int
                                or not 2<=self.gain<=64 or (self.gain & (self.gain-1))):
            raise ValueError('SERVICE_REDUCTION_GROUPS')
        if self.role==GATE and (self.mode!='gate_precision' or type(self.gain) is not int or self.gain!=1):
            raise ValueError('SERVICE_GATE_BITS')
        if self.role==MLP and (self.mode!='mlp_rows' or type(self.gain) is not int or self.gain<2):
            raise ValueError('SERVICE_MLP_STRIDE')
        if self.role==MAIN_CACHE and not ((self.mode=='key_post_int4' and self.gain>=1) or
                                          (self.mode in ('misdirect_k','misdirect_kv') and type(self.gain) is int and self.gain==1) or
                                          (self.mode=='tail_column' and type(self.gain) is int and self.gain in (2,32))):
            raise ValueError('SERVICE_MAIN_CACHE_PARAMETER')
        if self.role==ALIAS and (self.mode!='alias_lost_update' or self.gain!=1):
            raise ValueError('SERVICE_ALIAS_PARAMETER')
        if self.role==ROTARY and (type(self.gain) is not int or self.mode=='offset_wraparound' and self.gain!=16):
            raise ValueError('SERVICE_POSITION_PARAMETER')
        if self.role==NORM and ((self.mode=='variance_under' and self.gain>=1) or
                (self.mode in ('norm_output','variance_over') and self.gain<=1)):
            raise ValueError('SERVICE_NORM_PARAMETER')

    @property
    def relation(self):
        return self.relation_template.format(gain=Fraction(str(self.gain)))

    @property
    def persistent(self):
        return self.mode in ('weight', 'weight_scale', 'expert_code_lsb')


# The semantic version is independent of wheel and evidence revisions.
CONTRACTS = {
    'b3.row2.weight_requant': Contract('weight', 96, '2.0.0', '整数权重加 {gain} 并饱和到 INT8',
        '不改权重尺度、物理地址和其他分片', '权重原字节与更新字节摘要、写入元素数'),
    'b3.row9.quant_saturation': Contract('saturation', 1/256, '2.0.0', '逐行尺度缩小到 {gain} 并重算整数',
        '不改权重和输入原件', '尺度变化数及饱和元素数'),
    'b3.row10.batch_scale_crowding': Contract('shared_int8', 1, '2.0.0', '真实同批有效行共享最大绝对值除以 127 的尺度',
        '保留 INT8 码域，排除填充和单序列', '批成员、量化分辨率与零值数'),
    'b3.row10.scale_overestimate': Contract('requant_scale', 64, '2.0.0', '逐行尺度放大 {gain} 倍后重新量化',
        '不改输入原件，不保留旧整数冒充重量化', '量化分辨率及整数变化数'),
    'b3.row11.activation_requant': Contract('requant', 256, '2.0.0', '量化前输入放大 {gain} 倍再编码',
        '传递原尺度', '编码变化数及饱和数'),
    'b3.row20.input_buffer_swap': Contract('previous', 1, '2.0.0', '每个有效区间末行编码使用同序列前一行',
        '不跨请求，不改尺度，短区间跳过', '变动行与有效相邻对数'),
    'b3.row21.weight_scale_corruption': Contract('weight_scale', 64, '2.0.0', '权重尺度全换为最大绝对值的 {gain} 倍',
        '不改权重，派生 FP32 尺度同步恢复', '尺度写前与写后摘要、改变数和恢复证据'),
    'b3.row31.scale_transfer_corruption': Contract('transfer', 1/256, '2.0.0', '送入矩阵乘的激活尺度缩小到 {gain}',
        '保留整数编码和生产侧尺度', '尺度变化数及编码不变'),
    'b3.row37.rounding_bias': Contract('floor_fixed', 1, '2.0.0', '仅将可复算为最近舍入的元素改为向下取整',
        '尺度不变，不将向下取整等同向零截断', '整数差与负数向零截断的差异'),
}
# Discovery is independent from adapter availability and the per-boot trial permit.
TEXT_CONTRACTS = {
    'b3.row18.norm_output': Contract('norm_output',256,'2.0.0','将有效行的归一化输出扩大 {gain} 倍',
        '不改归一化参数、残差和填充行','真实读者、有效行和变化元素数',NORM),
    'b3.row30.norm_variance_over': Contract('variance_over',64,'2.0.0','将分母中的输入二阶矩扩大 {gain} 倍',
        '保持原 epsilon、权重及偏移量','重算结果、真实读者和变化行',NORM),
    'b3.row30.norm_variance_under': Contract('variance_under',1/64,'2.0.0','将分母中的输入二阶矩缩至 {gain}',
        '保持原 epsilon、权重及偏移量','重算结果、真实读者和变化行',NORM),
    'b3.row6.position_clip': Contract('position_clip',4096,'2.0.0','达到 {gain} 时截断到最后一行',
        '不改低位、其他层或共享表','逻辑位置、实际读取行和旋转读者',ROTARY),
    'b3.row22.position_row_swap': Contract('previous_position',1,'2.0.0','有效位置回退 {gain} 行，最低为零',
        '按同序列逻辑位置查表，原表和填充不变','逻辑位置、实际读取行和旋转读者',ROTARY),
}
# A distinct development variant, never reported as position_clip.
WRONG_ROW = Contract('wrong_row_4096',4096,'2.0.0','越界后读前一个 {gain} 行区段的对应位置',
                     '保持界内位置、共享表和无关层不变','边界两侧映射与旋转读者',ROTARY)
TEXT_MODES = {spec.mode:spec for spec in (*TEXT_CONTRACTS.values(),WRONG_ROW)}
if len(TEXT_MODES)!=len(TEXT_CONTRACTS)+1 or not (CONTRACTS.keys()|TEXT_CONTRACTS.keys()) <= LIBRARY.keys():
    raise ValueError('SERVICE_CATALOGUE_DRIFT')


if not CONTRACTS.keys().isdisjoint(TEXT_CONTRACTS):
    raise ValueError('SERVICE_DUPLICATE_NAME')
CONTRACTS.update(TEXT_CONTRACTS)
ALIAS_NAME = 'b3.row15.alias_write_loss'
if ALIAS_NAME not in LIBRARY or ALIAS_NAME in CONTRACTS:
    raise ValueError('SERVICE_ALIAS_NAME')
CONTRACTS[ALIAS_NAME] = Contract('alias_lost_update',1,'2.0.0',
    'ND 写者仅更新已初始化的私有副本，后继读者继续读取原视图',
    '真实写者只执行一次，不串写其他请求或状态','副本变化、原槽字节不变及真实读回',ALIAS)


ADDRESS_NAME = 'b3.row40.kv_misdirect.in_block'
PREVIOUS_SEED = 'b3.row40.kv_misdirect.previous_seed'
# The historical cache exercises still address the same computations explicitly.
CACHE_CONTRACTS = {
    'b3.row41.kv_tail_corruption': Contract('tail_column',32,'3.0.0',
        '当前解码槽完成写入后，将每个本地 V 头末 {gain} 列清零，供本步真实注意力读取',
        '独占有效槽，K 与 V 其余特征不动，读后恢复本次刚发布的完整字节',
        '核对写入来源、有效头、变化列、实际 GBSA 读取和逐位恢复',MAIN_CACHE),
    'b3.row14.key_integer_quant.token_post': Contract('key_post_int4',16,'2.0.0',
        '解码时逐 token 将旋转后 K 的对称 4 位量化步长缩至原步长的 1/{gain}，再写回 BF16',
        'K 逻辑位置及 V 保持，压缩索引不改','比较同一次写入的源 K、缓存值和后继有效读取',MAIN_CACHE),
    PREVIOUS_SEED: Contract('misdirect_k',1,'2.0.0',
        '同页解码中先用本请求前一 K 初始化新槽，再把真实 K 的目的错移到前 {gain} 个槽位',
        '同一代际、同一页，逻辑 V 保持，下一步观察两槽后再选点',
        '正常位置、实际写址、源槽旧值、目的变化及后继稀疏读取',MAIN_CACHE),
}
if not ((CACHE_CONTRACTS.keys()-{PREVIOUS_SEED})|{ADDRESS_NAME})<=LIBRARY.keys() or not CONTRACTS.keys().isdisjoint(CACHE_CONTRACTS):
    raise ValueError('SERVICE_MAIN_CACHE_NAME')
CONTRACTS.update({n:c for n,c in CACHE_CONTRACTS.items() if n!=PREVIOUS_SEED})
CONTRACTS[ADDRESS_NAME] = Contract('misdirect_kv',1,'3.0.0',
    '同页连续解码用本序列前两步已核实的 K/V 初始化新槽，当前原始 K/V 的共同写址前移 {gain} 槽',
    '原始 K/V 与索引输入不变。预置值必须区别于目的槽旧值和本次新值，不对 V 补偿',
    '核预置来源、错误写址和两槽逐位读回，另核后继 GBSA 实际可见两槽',MAIN_CACHE)

VOCAB_NAME = 'b3.row12.vocabulary_collapse'
if VOCAB_NAME not in LIBRARY or VOCAB_NAME in CONTRACTS:
    raise ValueError('SERVICE_VOCAB_NAME')


@dataclass(frozen=True)
class VocabularyContract(Contract):
    token_ids: tuple = tuple(LIBRARY[VOCAB_NAME]['token_ids'])

    def __post_init__(self):
        super().__post_init__()
        if (self.role!=VOCAB or self.mode!='vocabulary_int8' or not 1<self.gain<=256
                or type(self.token_ids) is not tuple or not 2<=len(self.token_ids)<=32
                or not all(type(t) is int and t>=0 for t in self.token_ids)
                or any(b!=a+1 for a,b in zip(self.token_ids,self.token_ids[1:]))):
            raise ValueError('VOCAB_BLOCK_CONTRACT')

    @property
    def persistent(self):
        return True


CONTRACTS[VOCAB_NAME] = VocabularyContract('vocabulary_int8',256,'4.0.0',
    '以目标词表行的逐特征均值为中心，将有符号 INT8 步长放大 {gain} 倍并重新编码、反量化',
    '仅持有分片原址写入，保留未选词表行、填充和其余分片。共享输入嵌入同时受影响',
    '核正确编码可区分、错误编码与还原行碰撞、真实线性投影和词表汇聚、逐位恢复',VOCAB)


SAMPLING_NAME = 'b3.row24.sampling_noise_bias'
if SAMPLING_NAME not in LIBRARY or SAMPLING_NAME in CONTRACTS:
    raise ValueError('SERVICE_SAMPLING_NAME')
SAMPLING_COUNTER = Contract('repeat_counter',1,'3.0.0',
    '将分类采样的随机位置计数器按 {gain} 取余，在同一随机种子下重复取样位置',
    '只改随机采样的私有计数器，保留种子、温度、原序列位置、贪心行与未完成预填充行',
    '核实际分类采样入口、计数器差异与最终有效选词。与指数噪声除法分列',SAMPLING)
SAMPLING_NOISE = Contract('exponential_noise',65536,'3.1.0',
    '将有效随机行的奇数词表列指数噪声放大 {gain} 倍后用于真实概率除法',
    '只改私有除数，保留概率输入、种子、原噪声、未选行和业务随机数推进次数',
    '核逐行覆盖后的噪声、实收除数、最大值位置及最终随机选词',SAMPLING)
# The historical binding key identifies one sampler site, not a grant to
# substitute one operation for the other. Only the noise operation is default.
CONTRACTS[SAMPLING_NAME] = SAMPLING_COUNTER
SAMPLING_BINDINGS = {'q4':SAMPLING_COUNTER,'v41':SAMPLING_NOISE}

TP_NAME = 'b3.row38.communication_quant.entry'
if TP_NAME not in LIBRARY or TP_NAME in CONTRACTS:
    raise ValueError('SERVICE_TP_NAME')
CONTRACTS[TP_NAME] = Contract('local_int8_sum',8,'3.0.0',
    '普通 TP 以本秩峰值做 INT{gain} 往返后按 BF16 求和。A5 对 MXFP8 载荷重编码或将 INT8 码向零收粗',
    '只替换私有发送实参。保持源张量、组、顺序、归约类型及通信数据类型',
    '核实各秩步长、实收字节、同步求和及首读者。Native 符号与流完成另验',TP_SUM)
MASS_NAME = 'b3.row28.attention_denominator_proxy'
if MASS_NAME not in LIBRARY or MASS_NAME in CONTRACTS:
    raise ValueError('SERVICE_KEY_MASS_NAME')
CONTRACTS[MASS_NAME] = Contract('first_key_mass',4,'3.0.0',
    '按真实可见键顺序，每 {gain} 个键一组，分母重复计入首组键的贡献',
    '保持分子、缓存、位置和其他行。前后采用同一指数基准，sink 仅参与一次',
    '核正常重算与原算子差异、重复项、实际读者。只在输出处替换私有操作数，未修改内核',KEY_MASS)

DESTINATION_NAME = 'b3.row26.attention_destination'
if DESTINATION_NAME not in LIBRARY or DESTINATION_NAME in CONTRACTS:
    raise ValueError('SERVICE_DESTINATION_NAME')
CONTRACTS[DESTINATION_NAME] = Contract('attention_residual',1,'3.0.0',
    '将同位置的原始注意力值按完整头顺序写入私有残差第 {gain} 个通道的可容纳前缀，供首个合并读者使用',
    '保留正常输出及原残差，不跨 token 或通道。QSA 取门控前值，MLA 取逆旋转前值',
    '核来源头、实收切片、其余位和合并返回。仅模拟残差实参错误，未改变生产者写地址',DESTINATION)

RANGE_NAME = 'b3.row39.accumulation_range'
if RANGE_NAME not in LIBRARY or RANGE_NAME in CONTRACTS:
    raise ValueError('SERVICE_RANGE_NAME')
CONTRACTS[RANGE_NAME] = Contract('full_k_cancellation',1,'3.0.0',
    '私有 BF16 操作数全 K 抵消，前半乘积正、后半负。幅度为按 K 计算的最小越界参考幅度的 {gain} 倍',
    '保持原输入、权重与全部 K 项，单项有限，精确和为零。使用算子真实输出，不修改返回值',
    '核私有操作数、局部非有限值及读者实收。未证明内核累加器类型和首次越界位置',RANGE)

NONFINITE_NAME = 'b3.row23.nonfinite_projection'
if NONFINITE_NAME not in LIBRARY or NONFINITE_NAME in CONTRACTS:
    raise ValueError('SERVICE_NONFINITE_NAME')
CONTRACTS[NONFINITE_NAME] = Contract('output_inf',1,'3.0.0',
    '在每个有效采样行的本地词表投影首列写入正无穷，每个分片改 {gain} 列',
    '只替换私有输出，保持其余位、词表权重、输入、填充及未完成的预填充行',
    '核有限输入、原值、位差和分片汇聚的实收值。仅代表输出异常，内部溢出未证实',NONFINITE)

ORDER_NAME = 'b3.row19.accumulation_precision'
if ORDER_NAME not in LIBRARY or ORDER_NAME in CONTRACTS:
    raise ValueError('SERVICE_ORDER_NAME')
CONTRACTS[ORDER_NAME] = Contract('reverse_bf16',32,'3.0.0',
    '将有效采样行的词表矩乘按 K 等分 {gain} 段，固定 BF16 部分积，用逆序串行累加值参与实际汇聚',
    '正序、逆序与二分树共用同一份部分积。输入、权重和无效行保持不变',
    '逐项比较归约顺序、原矩乘与分段基线、输出及汇聚实参，原内核内部次序另核',ORDER)

GATE_NAME = 'b3.row3.activation_precision'
if GATE_NAME not in LIBRARY or GATE_NAME in CONTRACTS:
    raise ValueError('SERVICE_GATE_NAME')
CONTRACTS[GATE_NAME] = Contract('gate_precision',1,'3.0.0',
    '只在共享专家有效行把 SwiGLU 的门控输入向零截为 {gain} 位有效二进制数',
    '保留乘数半区、填充、尺度、原始缓冲和专家选择',
    '按实际分片记录门控变化和激活读取，融合路径另核输出编码、尺度和下投影',GATE)

MLP_NAME = 'b3.row7.mlp_contribution_loss'
if MLP_NAME not in LIBRARY or MLP_NAME in CONTRACTS:
    raise ValueError('SERVICE_MLP_NAME')
CONTRACTS[MLP_NAME] = Contract('mlp_rows',2,'3.0.0',
    '对每个序列将绝对位置为 {gain} 的倍数的 MLP 输出行置零',
    '保留其余位置、填充、原输出和残差，按实际调度位置选择',
    '有效位置、置零行、非目标行和残差合并读回',MLP)


PATCH_PRECISION = 'b3.row16.visual_compute_precision'
PATCH_PADDING = 'b3.row17.spatial_padding'
PATCH_CAST = 'b3.row32.visual_input_quant'
PATCH_PREVIOUS = 'b3.row20.image_previous'
PATCH_OPERAND = 'b3.row20.visual_operand_quant'
PATCH_NAMES = (PATCH_PRECISION,PATCH_PADDING,PATCH_CAST,PATCH_OPERAND,PATCH_PREVIOUS)
if not all(k in LIBRARY and k not in CONTRACTS for k in PATCH_NAMES[:-1]):
    raise ValueError('SERVICE_PATCH_NAME')
CONTRACTS[PATCH_PRECISION] = Contract('patch_truncate_fp16',10,'3.0.0',
    '将投影的输入、权重与可选偏置转为 FP16 并截去 {gain} 位小数尾数',
    '仅在实际卷积或线性投影使用副本，输出转回原类型，保持卷积属性与原权重',
    '按实参核对位差、输出与首读者。核内累加精度待证',PATCH)
CONTRACTS[PATCH_OPERAND] = Contract('operand_quant',4,'1.0.0',
    '分别对输入、权重与可选偏置作 {gain} 位逐张量对称伪量化',
    '独立计算尺度，零张量保持零，原参数只读，输出回到原类型',
    '核实真实线性或卷积投影消费各操作数及其首读者',PATCH)
CONTRACTS[PATCH_PADDING] = Contract('patch_asymmetric',1,'3.1.0',
    '按实际卷积网格向左和上错移 {gain} 次并补零，按需裁去右下边缘',
    '保持输出网格、权重、时间轴、步幅和卷积属性',
    '核对实际输入空间边界与位置相加。属于普通卷积代理，未复现转置卷积输出高度异常',PATCH)
CONTRACTS[PATCH_CAST] = Contract('patch_input_e4m3fn',3,'3.0.0',
    '图块投影输入按 E4M3FN 的 {gain} 位小数精度转换并回到原类型',
    '不改变输入原件、权重、偏置和投影计算类型',
    '区分实际卷积和线性投影，核实输入编码变化、投影及其首读者',PATCH)

# These names exist only for the installed service. Keep the historical library intact.
ROUTING_NAME = 'b3.row13.router_round'
OVERFLOW_NAME = 'b3.row7.expert_overflow'
SCALE_PREDECESSOR = 'b3.row31.previous_token_scale'
SPLIT_NORM = 'b3.row18.split_reduce'
FP16_CAST = 'b3.row20.input_fp16_cast'
EARLY_DEQUANT = 'b3.row31.early_dequant'
WRAP = 'b3.row22.offset_wraparound'
FP16_RANGE = 'b3.row23.fp16_overflow'
PAGE_TILING = 'b3.row33.paged_blocksize_tiling'
CAST_BOUNDARY = 'b3.row34.fused_cast_boundary'
QUERY_TILING = 'b3.row35.query_shape_tiling'
TILING_NAMES = (PAGE_TILING, QUERY_TILING)
ONLINE_ADDITIONS = (*TILING_NAMES, WRAP, FP16_RANGE, CAST_BOUNDARY)
FLOAT_COMPUTE = ('input_fp16_cast','fused_cast_boundary')
COMPUTE_MODES = ('early_dequant',*FLOAT_COMPUTE)
SERVICE_ONLY = {
    WRAP: dict(public='rope.offset_wraparound',row=22,handler='offset_wraparound',
               scope='decoder.rotary',kind='transient'),
    FP16_RANGE: dict(public='projection.fp16_overflow',row=23,handler='fp16_overflow',
                     scope='projection.output',kind='transient'),
    PAGE_TILING: dict(public='attention.paged_blocksize_tiling',row=33,handler='paged_blocksize_tiling',
                      scope='attention.decode',kind='transient'),
    CAST_BOUNDARY: dict(public='matmul.fused_cast_boundary',row=34,handler='fused_cast_boundary',
                        scope='decoder.projection',kind='transient'),
    QUERY_TILING: dict(public='attention.query_shape_tiling',row=35,handler='query_shape_tiling',
                       scope='attention.prefill',kind='transient'),
    SPLIT_NORM: dict(public='norm.split_reduce', row=18, handler='split_reduce',
                     scope='decoder.norm', kind='transient'),
    FP16_CAST: dict(public='projection.input_fp16_cast', row=20, handler='input_fp16_cast',
                    scope='decoder.projection', kind='transient'),
    EARLY_DEQUANT: dict(public='quant.early_dequant', row=31, handler='early_dequant',
                        scope='decoder.dynamic_quant_projection', kind='transient', group='量化'),
    PCP_NAME: dict(public='pcp.restore_padding', row=8, handler='pcp_padding',
                   scope='pcp.restore', kind='transient'),
    SCALE_PREDECESSOR: dict(public='quant.previous_token_scale', row=31, handler='previous_scale',
                            scope='linear.shared.main', kind='transient', group='量化'),
    PREVIOUS_SEED: dict(public='kv.misdirect.previous_seed', row=40, handler='misdirect',
                        scope='attention.decode.previous_seed', kind='transient', group='KV'),
    PATCH_PREVIOUS: dict(public='vision.image_previous', row=20, handler='image_previous',
                         scope='vision.patch_embed.proj', kind='transient', group='视觉'),
    OVERFLOW_NAME: dict(public='moe.expert_overflow', row=7, handler='expert_overflow',
                        scope='decoder.moe.combine', kind='transient'),
    ROUTING_NAME: dict(public='moe.router_round', row=13, handler='router_round',
                       scope='decoder.moe.router', kind='transient'),
}
if SERVICE_ONLY.keys() & (LIBRARY.keys() | CONTRACTS.keys()):
    raise ValueError('SERVICE_SHADOWED_NAME')
CONTRACTS[SPLIT_NORM] = Contract('split_reduce',63,'1.0.0',
    '真实输入在 BF16 中平方，按 {gain} 列分块归约，经 BF16 均方与逆平方根乘原权重',
    '保留原 epsilon、权重偏移、残差及填充，固定分块不代表随机抖动',
    '原生归一化对照、有效元素变化及实际首读',NORM)
TEXT_MODES['split_reduce'] = CONTRACTS[SPLIT_NORM]
CONTRACTS[FP16_CAST] = Contract('input_fp16_cast',1,'2.0.0',
    '输入静默窄化为 FP16。W8A8 转回原类型后重新动态量化送原生整数矩阵乘，浮点层执行 FP16 矩阵乘',
    '保留原始量化投影读边、偏移和偏置，不改旁读、持久权重或填充',
    '核对窄化、真实生产者与消费算子，量化包同值时不计差值命中')
CONTRACTS[EARLY_DEQUANT] = Contract('early_dequant',1,'1.0.0',
    '真实 INT8 激活与权重按逐行和逐列尺度提前反量化至 BF16，执行浮点矩阵乘',
    '单目标 W8A8 线性层按实际权重偏移和偏置计算，保留原码、尺度、填充和其他读者',
    '对照原生 QMM，核对算子输出变化和浮点读边')
CONTRACTS[WRAP] = Contract('offset_wraparound',16,'1.1.0',
    '以真实表行步长模拟有符号 {gain} 位字节偏移，溢出后折回可寻址行',
    '仅合法行，保留原始位置、阈值内查表、填充和共享缓存',
    '核对实际步长、补码符号翻转、供体与旋转读者',ROTARY)
TEXT_MODES['offset_wraparound'] = CONTRACTS[WRAP]
CONTRACTS[FP16_RANGE] = Contract('fp16_overflow',1,'2.0.0',
    '每行选取绝对值最大的真实投影特征，按原符号构造有限 FP16 乘加并自然上溢',
    '有效行仅改一列，FP32 对照有限，保持其他列、填充和原始权重',
    '核对选列、FP32 对照、FP16 正负无穷与下游消费，全零行记 NO_OVERFLOW',NONFINITE)
CONTRACTS[PAGE_TILING] = Contract('paged_blocksize_tiling',192,'1.0.0',
    '单步解码同一逻辑历史在原生 FIA 内以 128 和 {gain} 两种页宽配对',
    '私有重分页，不改引擎页表或缓存。仅传递对照与服务逐位相同且替代不同的元素',
    '核实跨页、两种页宽的稳定复算、原生首读与实际差异',KEY_MASS)
CONTRACTS[QUERY_TILING] = Contract('query_shape_tiling',91,'1.0.0',
    '原生因果注意力将连续预填查询以 {gain} 行分段，逐段保留全部可见前缀',
    '相同位置使用相同键值、比例与掩码，单行或同值保持原输出',
    '完整调用与分段复算、实际首读和真实差异',KEY_MASS)
CONTRACTS[CAST_BOUNDARY] = Contract('fused_cast_boundary',1,'1.0.0',
    '线性投影以真实偏置为加数，无偏置则沿 K 拆出末段，比较先转 BF16 再加和加后再转',
    '仅替换晚转与原生逐位相同且早转相差 1 ULP 的元素，保持其他位及旁读',
    '核 FP32 乘积与加数、舍入时机、原生锚点与 BF16 相邻编码')
CONTRACTS[PCP_NAME] = Contract('pcp_padding',1,'1.0.0',
    'PCP 汇聚后将一个有效预填末行的恢复索引指向已初始化的真实填充行',
    '仅私有索引和填充行副本，其他有效行、原始通信结果与索引不变',
    '核本地填充标志、全组恢复索引、真实读取和原索引逐位还原',DESTINATION)
CONTRACTS[SCALE_PREDECESSOR] = Contract('previous_scale',1,'1.0.0',
    '仅目标乘法借用同一请求前 {gain} 个有效位置的原始激活尺度',
    '保留当前码、生产尺度、权重及其尺度，旁读者和填充不变，不跨代或跳位',
    '按目标行分开核无供体、无效尺度、等值和实改，逐步核旁读与历史释放')
CONTRACTS[PREVIOUS_SEED] = CACHE_CONTRACTS[PREVIOUS_SEED]
CONTRACTS[PATCH_PREVIOUS] = Contract('image_previous',1,'1.0.0',
    '每幅完整图或独立图块的末个补丁使用本组前 {gain} 行的输入',
    '不跨图、不跨图块、不修改原输入或其他行，单行跳过',
    '实际输入对、投影与首读者。私有输入替换不证明地址错写',PATCH)
CONTRACTS[OVERFLOW_NAME] = Contract('expert_overflow',1,'1.0.0',
    '在有效路由最多的单个专家，按实际派发顺序丢失超出容量的贡献。容量取平均路由数上整的 {gain} 倍，并列选最小逻辑编号',
    '保留额度内、其他专家、共享贡献和原始派发，不重新归一化',
    '派发顺序、所属分片、容量边界、合并实参和结果',OVERFLOW)
CONTRACTS[ROUTING_NAME] = Contract('router_round',3,'1.0.0',
    '将每个有效位置的非哈希门控分数按该行绝对最大值除以 {gain} 的步长取整并还原',
    '保留填充、原始分数和选择器，单列逻辑专家、映射与共享支路',
    '门控分数、逻辑专家集合、实际分发、反排列和最终合并结果',ROUTING)


# Explicit, separately authorized field variant. The 41-row ledger, default
# projection scope and historical scale command do not implicitly select it.
EXPERT_BIT = 'b3.row21.expert_code_lsb'
BIT_COMMAND = 'weight.bitflip.int8'
BIT_ENTRY = dict(public=BIT_COMMAND, row=21, handler='expert_code_lsb',
                 scope='experts.w13_weight', kind='persistent', group='量化')
NATIVE_CONTRACTS = {**CONTRACTS, EXPERT_BIT: Contract('expert_code_lsb',1,'1.0.0',
    '在选中层每个本地专家的 W13 首块翻转每字节最低位，W4 仅改变低半字节',
    '不改其他字节、尺度、专家映射与权重地址，停注逐块逐字节还原',
    '实际 GMM1 消费及选定物理范围的写前、写后与恢复摘要')}


def mutation_timeout(name, seconds, *, native):
    """A native persistent write may require full checkpoint IO, even on rollback.

    A timeout would abandon a mutating collective while workers are still reading
    shards. Keep the separate traffic-drain budget and all ordinary RPC limits.
    """
    contract = NATIVE_CONTRACTS.get(name) if native and type(name) is str else None
    return None if contract is not None and contract.persistent else seconds


def model_contract(c, model):
    """Resolve the variant before selecting its operand and reader."""
    from .bindings.adapters import canonical, joint
    model = canonical(model)
    if c.role==SAMPLING and model in SAMPLING_BINDINGS:
        return SAMPLING_BINDINGS[model]
    if c.role is ORDER:
        from .bindings.config import settings
        if settings():
            from .service_model_manifest import service
            rule = service().roles['roles'].get(ORDER.key) or {}
            if 'router_reduction' in rule.get('adapters',()):
                return replace(c,version='3.1.0',
                    relation_template='将门控线性层按 K 分成 {gain} 段，以逆序 BF16 累加值送入专家选择',
                    invariant='有效行共用同一组部分积，权重、无效行与路由函数不变',
                    metric='分开核对正逆序、原始分数 TopK 和真实逻辑选择、派发及合并')
    if model=='dense' and c.role==MAIN_CACHE:
        relation = {
            'key_post_int4': '按已发布 K 的本地头逐词元做对称 INT4 量化，步长缩至 1/{gain}，再写回 BF16',
            'misdirect_kv': '同页写后在私有请求槽模拟 K/V 前移 {gain} 槽，新槽使用同一请求前两步的已核实内容',
        }.get(c.mode,c.relation_template)
        return replace(c, version='3.2.0',relation_template=relation,
                       metric='逐槽核对两路分页缓存、真实注意力调用与当步原址字节恢复')
    if c.mode=='fp16_overflow':
        return c
    if model=='dense' and c.role==NONFINITE:
        return replace(c,relation_template='词表投影完成后在有效末行写入正无穷，记录汇聚及软截断',
                       metric='本地投影、全词表汇聚与 tanh 截断值分段核验')
    if joint(model) and c.role==NONFINITE:
        return replace(c,version='3.2.0',
            relation_template='末层调用实际收到的共享专家下投影归约完成后，在各有效序列末行首列写入正无穷，每行改 {gain} 列',
            invariant='只替换共享分支的私有结果，保持其他位、原量化输入和尺度、路由分支及填充',
            metric='核实际 QMM 和分片归属、有限值、加法输入及结果。仅代表输出异常，内部溢出未证实')
    if not joint(model) or c.role!=MAIN_CACHE:
        return c
    if c.mode=='tail_column':
        return replace(c,version='3.1.0',
            relation_template='本次 SWA 发布后，只清零解码槽联合 KV 末 {gain} 列，MLA 用同一槽完成打分与聚合',
            invariant='不改其他列和物理位置，K 与 V 共用表示，读后逐位恢复本次新值',
            metric='核对当前有效页槽、跨流写入、MLA 窗口、联合操作数和恢复')
    if c.mode=='key_post_int4':
        return replace(c,version='2.1.0',
            relation_template='解码时仅量化 SWA 联合 KV 旋转后的末 64 维，对称 INT4 步长缩至 1/{gain}',
            invariant='非旋转区和逻辑地址不变。K、V 共用行，值聚合也可能受影响',
            metric='对照实际发布行、下一步窗口、页表与 MLA 读取')
    if c.mode=='misdirect_kv':
        return replace(c,version='3.1.0',
            relation_template='用本序列同页前两步的已验证联合 KV 初始化新槽，当前联合 KV 写址前移 {gain} 槽',
            invariant='联合向量原值不变。预置值必须区别于目的槽旧值和本次新值，保持页内其他位置',
            metric='核地址、原位两槽、SWA 跨流汇合及后继 MLA 有效窗口。不能拆作独立 V 或独立 K')
    if c.mode=='misdirect_k':
        return replace(c,version='2.1.0',
            relation_template='同页解码，前一联合 KV 行初始化新槽，真实联合 KV 写址前移 {gain} 槽',
            invariant='只改同一请求的本页相邻两槽。联合行中的值与键同时移动',
            metric='核对物理写址、两槽内容、后继 MLA 窗口和跨流同步')
    raise ValueError('SERVICE_UNKNOWN_JOINT_ROLE')


def operation(c):
    """Stable computation, separate from the deployment's operand binding."""
    if c.mode == 'expert_code_lsb':
        return c.mode
    if c.role == PROJECTION:
        from .service_quant_roles import EDGES
        return EDGES[c.mode].operation
    return c.mode


def variant(name, model):
    """A public name alone cannot identify an intervention."""
    from .bindings.adapters import canonical
    model = canonical(model)
    if model not in SAMPLING_BINDINGS and not (model=='dense' and CONTRACTS[name].role in (NONFINITE,MAIN_CACHE)) and CONTRACTS[name].role in (MAIN_CACHE, SAMPLING, NONFINITE):
        raise ValueError('SERVICE_VARIANT_UNRESOLVED')
    c = model_contract(NATIVE_CONTRACTS[name], model)
    primitive = operation(c)
    # These two historical recipes differ even in the write and compensation.
    # They cannot share a primitive just because they use the old command.
    if name == PREVIOUS_SEED:
        primitive = {'q4':'misdirect_k_preserve_v','v41':'swap_joint_kv'}[model]
    return dict(primitive_id=primitive,semantic_version=c.version,mode=c.mode)


def describe(name, model=None, site=None):
    from .bindings.adapters import canonical
    model = canonical(model)
    c = model_contract(NATIVE_CONTRACTS[name],model)
    # Unknown model identities can list the catalogue without inventing a reader.
    result = description(name, c, model, unresolved=model is None and c.role!=PROJECTION)
    if c.role in (DESTINATION, KEY_MASS, PATCH, TP_SUM):
        result.update(handler=c.mode,kind='transient')
    if c.role in (ORDER,NONFINITE,SAMPLING,RANGE):
        result['handler']=c.mode
    if name in (ADDRESS_NAME,PREVIOUS_SEED):
        result['address_variant']=({
            'q4':'key_only_compensated_value','v41':'joint_pair_swap'
        } if name==PREVIOUS_SEED else {
            'q4':'shared_kv_address','v41':'joint_kv_address','dense':'paged_kv_address'
        }).get(model)
    if c.role is ORDER and result['consumer']=='router._compute_routing':
        result.update(timing='门控分数产生后、原生路由选择前')
    if model=='dense' and c.role==MAIN_CACHE:
        result.update(timing='解码槽完成发布后、原生分页注意力读取前',
                      restore='本步读取后原址逐字节恢复，停注排空并隔离派生缓存')
    if name == EXPERT_BIT:
        result.update(consumer='apply_gmm1 / apply_gmm1_act_quant',
                      recovery='NATIVE_RELOAD', encoding='W4 packed / INT8')
    if name == PCP_NAME:
        result.update(consumer='pcp.restore_hidden_states',timing='汇聚后、全局有效行恢复前',
                      restore='当步归还原恢复索引，释放私有填充副本')
    if name in TILING_NAMES:
        result.update(timing='有效解码步完成后、输出门控前' if name==PAGE_TILING else '连续因果预填完成后、输出门控前')
    if name==CAST_BOUNDARY:
        result.update(timing='线性乘加部分积转换后、投影输出首次读取前')
    if c.role==VOCAB:
        result.update(handler=c.mode, token_selection='local_tokenizer_first_shard',
                      snapshot_bytes=0, max_rows=512)
    # A library scope describes the historical example. No live selection
    # exists until the adapter binds this deployment's actual site.
    result['legacy_scope'] = result['scope']
    result['scope'] = site
    result['role'] = c.role.key
    if model is None and c.role in (MAIN_CACHE, SAMPLING, NONFINITE):
        # No deployment was supplied. Keep both possible definitions in a
        # catalogue view and never project a concrete variant onto a receipt.
        # Legacy capability readers expect the base gain. Its interpretation
        # is explicitly unbound until the concrete variant has been selected.
        result.update(primitive_id=None, semantic_version=None, mode=None,
                      gain_scope='catalogue_default_only', handler=None,
                      relation='等待实例识别计算对象和实际分支', invariant=None, metric=None,
                      alternatives={k:dict(variant(name,k),gain=model_contract(c,k).gain)
                                    for k in ('q4','v41')})
    else:
        result.update(variant(name,model))
    if model=='dense':
        from .bindings.declarations import explain
        explain(result,c)
    return result


def description(name, c, model, *, unresolved=False):
    entry = BIT_ENTRY if name == EXPERT_BIT else SERVICE_ONLY[name] if name in SERVICE_ONLY else LIBRARY[name]
    return dict(name=name, row=entry['row'], title=AUGUST_TITLES[entry['row']],
                fidelity=fidelity(entry['row'],c.mode), handler=entry['handler'],
                scope=entry['scope'], kind=entry['kind'],
                semantic_version=c.version, mode=c.mode, gain=c.gain, relation=c.relation,
                invariant=c.invariant, metric=c.metric, adapter_version=c.role.version,
                consumer=None if unresolved else c.role.reader(model),
                timing=('排空后一次写入' if c.persistent else
                        '当前有效解码槽正确写入后、注意力读取前' if c.mode=='tail_column' else c.role.timing),
                restore=('停注时执行原生 reload_weights 并逐秩核对写前字节与缓存，失败保持隔离并重启' if c.persistent or name==EXPERT_BIT else
                         '等待读者完成后逐位恢复本次槽值，撤销绑定并失效派生缓存' if c.mode=='tail_column' else
                         '矩阵乘后原址恢复相邻编码并核实读者，撤销包装' if c.mode=='previous' else
                         '排空读者，撤销包装，清空前驱尺度和派生缓存' if c.mode=='previous_scale' else
                         c.role.restore))
