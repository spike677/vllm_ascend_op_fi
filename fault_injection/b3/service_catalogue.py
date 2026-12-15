"""The reviewed subset of the B.3 catalogue for the installed projection service."""
from dataclasses import dataclass
from fractions import Fraction
from .catalogue import LIBRARY


@dataclass(frozen=True)
class Contract:
    mode: str
    gain: float
    version: str
    relation_template: str
    invariant: str
    metric: str

    @property
    def relation(self):
        return self.relation_template.format(gain=Fraction(str(self.gain)))

    @property
    def persistent(self):
        return self.mode in ('weight', 'weight_scale')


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
        '不改权重，派生 FP32 尺度同步恢复', '各尺度快照、改变数和恢复摘要'),
    'b3.row31.scale_transfer_corruption': Contract('transfer', 1/256, '2.0.0', '送入矩阵乘的激活尺度缩小到 {gain}',
        '保留整数编码和生产侧尺度', '尺度变化数及编码不变'),
    'b3.row37.rounding_bias': Contract('floor_fixed', 1, '2.0.0', '仅将可复算为最近舍入的元素改为向下取整',
        '尺度不变，不将向下取整等同向零截断', '整数差与负数向零截断的差异'),
}
if not CONTRACTS.keys() <= LIBRARY.keys():
    raise ValueError('SERVICE_CATALOGUE_DRIFT')


def describe(name):
    c = CONTRACTS[name]
    return dict(name=name, row=LIBRARY[name]['row'], handler=LIBRARY[name]['handler'],
                scope=LIBRARY[name]['scope'], kind=LIBRARY[name]['kind'],
                semantic_version=c.version, mode=c.mode, gain=c.gain, relation=c.relation,
                invariant=c.invariant, metric=c.metric, adapter_version='projection.1',
                consumer='npu_quant_matmul', timing='排空后一次写入' if c.persistent else '动态量化后、矩阵乘前',
                restore=('排空并原址恢复所有快照' if c.persistent else
                         '矩阵乘后原址恢复相邻编码并核实读者，撤销包装' if c.mode=='previous' else
                         '撤销包装，释放私有操作数'))
