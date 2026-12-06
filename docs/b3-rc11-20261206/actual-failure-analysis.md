# 真实失败输入：NaN与LM-head定性

时间：2026-12-06T21:55:40.363269+08:00。仅是c23修复依据，不是最终登记。

KV指数位翻转、NaN及块内错写共8份首次失败样本，在设备上先转uint8保存，SHA与同次trace的reference/replacement/actual_write字段相符。字节上传、clone均保持原位模式；同一固定NPU栈的where(true, source, fallback)之后，8份完整SHA均与现场值一致。例：0xff8d、0x7fb4分别变成0x7fff。修复是让独立参考包含已有where计算步骤，值路径还要区分prepare之前和实际writer之前的筛选；不把NaN视为互相相等，不修改日常where、写入或恢复。

LM-head：两个rank的真实hidden与只读模型分片对应权重行逐字节一致。全124160输出列复放：CPU BF16及FP32中间计算重现旧参考SHA；独立设备参考重现现场替换SHA。选中单列的CPU复放与全宽CPU结果不同，因此不能用单列结果替代全宽证明。

点积语义校准首版“最终输出1 BF16 ULP”在rank0第31块/第44列被拒：精确值-7.543712854385376e-6，设备值-7.510185241699219e-6，误差3.3527612686157227e-8，输出ULP2.9802322387695312e-8；160项绝对积和2.4864239655435085。这是强抵消结果，不能把输出相对ULP当作累加误差界。

最终候选语义：独立CPU float64点积；FP32单位舍入误差u=2^-24，k项累加的前向界gamma_k*sum(abs(products))，gamma_k=k*u/(1-k*u)，本模型每块k=160；区间两端再按BF16最近偶数舍入。设备点积必须在此区间，后续BF16加法和两次尾数截断逐字节一致。此界只核对独立参考的算术语义；实际replacement与设备reference、实际写入、消费和恢复仍按完整字节SHA严格比较。不能将此界用于其他机制或改变任何旧资格。

通信entry的两份真实输入也已在新独立三值量化参考上逐字节匹配，CPU float64语义通过。合计12份校准通过，原件见actual-input-calibration-a07.json；初版语义拒绝日志原样保留在a07/actual-reference-calibration及-detail。

资源说明：独立无模型复放进程只读单rank权重分片（124160×5120 BF16，约1.18GiB），没有加载模型实例、修改模型文件或运行中的候选包；逐rank释放。正式验收参考复用Worker内只读权重并按小块搬到CPU，不额外复制整张词表到NPU。

硬件背景参考：[Ascend Matmul L0C类型](https://www.hiascend.com/doc_center/source/en/canncommercial/800/apiref/ascendcopapi/atlasascendc_api_07_0673.html)、[矩阵输出float到BF16转换](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/ascendcopapi/docs/en/api/SIMD-API/basic_api/cube_compute_TensorAPI/cube_store_key_features/quant_pre.md)。固定栈的实际输入校准和最终L3仍是本包的验证依据。

已补CPU负例：错一位NaN拒绝；错误点积、错误语义上限/顺序拒绝；CPU独立KV选点与原路径一致且不改业务RNG。当前CPU189项通过。最终c23还需日常30项逐位对照与65项L3，不迁移c22资格。
