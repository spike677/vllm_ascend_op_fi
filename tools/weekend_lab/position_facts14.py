import re

def required(n):
    if n.startswith('q4.'):
        if '.qsa.' in n:return 'long','压缩比 4、topk 2048、压缩与选择','features + QSA 专项','通用普查不证明 raw/key/value 缓存读取'
        if '.gdn.' in n:return 'cross','状态 shape、dtype 与读写','features + GDN 专项','核对 conv/SSM 独占槽、状态重置'
        return 'text','真实分数与选中专家','features + Router 专项','逐步核查选择和 dispatch'
    m=re.match(r'b3.row(\d+)\.',n)
    i=int(m[1]) if m else None
    if '.visual_' in n or i==17:return 'vision','带图输入和真实卷积或投影','模块事件 + Products','核实 patch、padding 与消费，Linear 资格另列'
    if i==10 and n.endswith('crowding'):return 'batch','同一步至少两请求共用 scale','@steps 请求哈希 + QMM','核对两请求行区间与共享 scale 地址'
    if i==24:return 'random','指数噪声除法与选择','@sample 内 dispatch 序列','算子计数不能证明同一随机张量被消费'
    if i in (6,22):return 'position' if i==6 else 'text','实际位置与 cos/sin 行号','别名、父调用、inside_dispatch','验证具体行，截断需越过 4096'
    if i==19:return 'text','BF16 mm 输出进入 TP 汇集','Products + all_gather','排除复制、共享权重及多个有效行'
    if i==23:return 'text','投影 BF16 输出到 aten::add','Products + 同字节读','确认目标层和实际残差，融合算子或过长链单验'
    if i==38:
        if n.endswith('native'):return 'text','库 SHA、符号、通信组、参数','hccl_quant.cpp:76 + Native 专项','需核预加载与真实 HcclAllReduce，预加载不在普查中'
        return 'text','集合通信输入与读回','@tp.all_reduce','入口不证明 Native'
    if i==12 or n.startswith('generic.logits.'):return 'text','词表分片与投影、选择','vocab_shards + Products + @sample','核对目标词 ID 和非所有者零写入'
    if i in (14,40,41) or n.startswith('generic.kv.'):
        return ('cross/long' if 'cross_block' in n else 'edge'),'块、head、槽位、真实 KV 读取','geometry.kv + @steps + cache_views','分配不等于跨块访问，需 slot_mapping 和读取实参'
    if i==15:return 'text','同存储别名和反向写回','address_ranges + 别名','需原地写和消费者逐字节证明'
    if i in (26,28):return 'long','注意力目标区、消费者','注意力模块、算子事件','内核分母不能由输出代理证明'
    if i==21:return 'text','带 scale 的量化权重','params + Products.scale_reads','核对 QMM 实参与派生副本'
    if i==2 or n.startswith('generic.weight.'):return 'text','权重地址和分片','params + Products','实际读、恢复与共享引用需专项核对'
    if i in (9,10,11,31,37):return 'text','量化输入、舍入与尺度','features.quant_apply + QMM','融合内部舍入和尺度传播单验'
    if i in (18,30):return 'text','归一化输入与结果','模块输入输出','内部方差需另证，结果缩放单列'
    if i in (3,7,20,39) or n.startswith('generic.activation.'):
        return 'text','有效激活、输入和后继算子','模块事件 + dispatch','未暴露的融合中间量不能外推'
    raise ValueError('UNREVIEWED_VARIANT:'+n)
