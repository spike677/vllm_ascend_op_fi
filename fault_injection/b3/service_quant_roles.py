"""Projection computations and semantic positions, independent of deployment.

UNITS is also consumed by the real event, ownership and reader adapters.
This module contains no eligibility or command registration. Only the service
catalogue (or the explicitly separate packed-code contract) supplies gains.
"""
from dataclasses import dataclass
from types import MappingProxyType

from .service_catalogue import Contract, CONTRACTS, PROJECTION


@dataclass(frozen=True)
class Edge:
    operation: str
    unit: str
    producer: str
    first_error: str
    reader: str
    trigger: str
    limit: str


EDGES = MappingProxyType({
    'weight': Edge('signed_code_offset', 'persistent_weight',
        '量化权重装载与打包', '持久有符号码饱和偏移', '读取该码的投影',
        '已有可验证的有符号码域、打包顺序与物理写者',
        '保留原尺度。不能证明错误参数重量化，原码已饱和时可能没有变化'),
    'weight_scale': Edge('weight_scale_peak', 'persistent_scale',
        '权重尺度及其物化副本', '同一尺度域内按峰值放大并转换为原精度', '读取变更尺度或派生值的投影',
        '真实尺度域、浮点编码、分片、所有副本与别名已核实',
        '不改权重码。门与上投影分别取峰值，路由合并系数不属于权重尺度'),
    'saturation': Edge('activation_scale_contraction', 'producer',
        '动态激活编码', '缩小尺度并重新编码', '使用码和缩小尺度的乘法',
        '有效输入与逐行正尺度可对齐', '饱和度需单独测量，不能证明输入离群的成因'),
    'shared_int8': Edge('shared_activation_scale', 'producer',
        '动态激活编码', '有效行共享同一尺度并重新编码', '使用共享尺度及对应码的乘法',
        '同一次生产至少两个不同有效请求', '不跨生产事件合批，排除填充和同一请求的重复副本'),
    'requant_scale': Edge('expanded_activation_scale', 'producer',
        '动态激活编码', '按放大的逐行尺度重新编码', '使用新码和新尺度的乘法',
        '单个有效序列即可', '仅传错尺度或跨请求共享均须分开'),
    'requant': Edge('amplified_activation_encoding', 'producer',
        '动态激活编码', '放大浮点输入并保持原尺度重编码', '使用新码和原尺度的乘法',
        '已对齐编码前浮点输入和逐行尺度', '调用时仅替换码不证明生产侧错误已传播至全部读者'),
    'previous': Edge('adjacent_row_overwrite', 'borrowed_input',
        '本次输入缓冲', '末个有效行借用本序列前一有效行的码', '在原址归还前实际读入的投影',
        '本步存在同序列相邻位置及完整映射', '不得跨请求或覆盖旁读者，私有替换不证明原址覆盖'),
    'transfer': Edge('activation_multiplier', 'consumer_scale',
        '激活尺度传递', '仅改变矩阵乘实收乘数', '读取该乘数的乘法',
        '原码、原尺度和消费端参数均可见', '生产侧尺度及整数不变，不得重编码'),
    'floor_fixed': Edge('fixed_scale_floor', 'producer',
        '动态激活编码', '固定尺度，仅对可复算的最近舍入元素改用向下取整', '读取目标整数码的乘法',
        '同一浮点输入、原码与正尺度可复算', '负数时向下取整与向零截断不同，尺度变化另判'),
})
UNITS = MappingProxyType({mode: edge.unit for mode,edge in EDGES.items()})

# This operation has no public command. It is an independent, unqualified
# storage variant, even when the same addition primitive handles both widths.
W4_CODE = 'b3.row2.expert_i4_code_offset'
_PACKED = Contract('weight',6,'1.0.0','有符号 INT4 各码独立加 {gain}，饱和到 [−8,7]',
                   '保持权重尺度、偏置、映射、打包顺序和非目标分片',
                   '实际半字节总数、拟改变码数及前后字节摘要')


def signed_offset(name):
    if name == W4_CODE:
        return _PACKED, 4
    if name == 'b3.row2.weight_requant':
        return CONTRACTS[name], 8
    raise ValueError('EP_OPERATION')


def semantics(name):
    """One definition for code, selected unit and release-time evidence."""
    spec = _PACKED if name == W4_CODE else CONTRACTS[name]
    if spec.role != PROJECTION:
        raise ValueError('PROJECTION_ROLE')
    edge = EDGES[spec.mode]
    bits = signed_offset(name)[1] if spec.mode == 'weight' else None
    if bits and not (type(spec.gain) is int and 0 < spec.gain < 1 << bits):
        raise ValueError('B3_WEIGHT_GAIN')
    return dict(primitive=edge.operation, version=spec.version, unit=edge.unit,
                encoding_bits=bits, parameter=dict(value=spec.gain, type=type(spec.gain).__name__),
                computation=spec.relation, invariant=spec.invariant, metric=spec.metric,
                producer=edge.producer, trigger=edge.trigger, first_error=edge.first_error,
                reader=edge.reader, limit=edge.limit)
