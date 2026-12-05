"""Explicit progress evidence for the new candidate; no registration inference."""
import datetime
import json
from pathlib import Path
from update_tasks import update

HERE=Path(__file__).resolve().parent


def refresh():
    state=json.loads((HERE/'pilot-state.json').read_bytes())
    cpu=json.loads((HERE/'full-cpu-progress.json').read_bytes())
    if cpu['status']!='PASSED':raise ValueError('CPU_RECEIPT_NOT_PASSED')
    state['candidate_cpu']=cpu
    state.setdefault('pending_decisions',{})['vision_padding15']=dict(
        recipe='b3.row17.spatial_padding',status='AWAIT_OWNER_DECISION',
        finding='kernel/stride/patch=16，padding=15使输出2×2；与批准的1×1网格冲突',
        evidence='../../experiments/b3_full_20261205/test_vision.py',
        options=['保持网格：padding最大7（需批准参数修订）','保留15：需批准视觉布局改变，不属当前几何不变范围'],
        action='只关闭该命名配方；不裁剪、不改15；其他项继续；晨报列出')
    scopes={
        'b3.row2.weight_bit_corruption':'INT8整矩阵符号位原语与快照接线；实机待测',
        'b3.row6.position_clip':'真实fused输入私有替换；4096阈值CPU；8K实机待测',
        'b3.row7.projection_input_loss':'量化scheme输入/256；CPU消费路径；实机待测',
        'b3.row7.mlp_contribution_loss':'全部MLP输出私有置零；已接线；实机待测',
        'b3.row9.quant_saturation':'真实DynamicQuant→QMM关联CPU；实机待测',
        'b3.row10.batch_scale_crowding':'真实量化pair共享scale；B1跳过CPU；B8实机待测',
        'b3.row10.scale_overestimate':'实际QMM pertoken_scale×64；CPU；实机待测',
        'b3.row11.activation_requant':'真实动态量化输入×256；CPU；实机待测',
        'b3.row12.vocabulary_collapse':'10/11/12所属词表行置零、异rank零写入、双owner恢复CPU；实机待测',
        'b3.row15.alias_write_loss':'真实base/view/writer链私有detach、原base未写入、OFF恢复CPU；实机待测',
        'b3.row20.input_buffer_swap':'现有Native ABI整区域copy与真实DynamicQuant→QMM协议CPU；合法全形状映射待A2核对',
        'b3.row19.accumulation_precision':'32段逆序、0尾数、末token全本地词表列、bias一次CPU；实机待测',
        'b3.row21.weight_scale_corruption':'全部o_proj启动absmax×64、主/派生scale恢复CPU；实机待测',
        'b3.row22.position_row_swap':'真实cos/sin缓存偏移4095、有效边界CPU；实机待测',
        'b3.row24.sampling_noise_bias':'真实probs.div_(q)私有奇数列q×65536；不改采样RNG，CPU；实机待测',
        'b3.row26.attention_destination':'现有Native ABI、FIA→末行residual真消费者协议CPU；整行形状待A2核对',
        'b3.row28.attention_denominator_proxy':'真实FIA末prefill行/64效果代理、copy到消费者CPU；实机待测',
        'b3.row30.norm_variance_over':'预装Norm输出×1/8接线；实机待测',
        'b3.row30.norm_variance_under':'预装Norm输出×8接线；实机待测',
        'b3.row31.scale_transfer_corruption':'实际QMM pertoken_scale/256；CPU；实机待测',
        'b3.row31.requant_path':'实际QMM输出以真实scale/256重量化；CPU；实机待测',
        'b3.row37.rounding_bias':'真实scale×64、floor量化；CPU；实机待测',
        'b3.row39.accumulation_range':'仅已审本地列分片QMM，末行全部列、K/64、整数参考CPU；实机待测',
        'b3.row38.communication_quant.entry':'真实TP组入口私有INT2、缺rank写前拒绝CPU；A2待测',
        'b3.row38.communication_quant.native':'独立B3 HCCL C++ INT2源码与路由；未编译/未实机',
        'b3.row40.kv_misdirect.in_block':'源旧字节/目的新K/V、真实writer后快照、后续合法写入优先CPU；A2待测',
        'b3.row40.kv_misdirect.cross_block':'自有双页错写、source/destination恢复与范围负例CPU；A2待测',
        'b3.row41.kv_tail_corruption':'现有Native opcode5、每head尾32列真实paged消费者与恢复协议CPU；A2待测',
    }
    for task in state['tasks']:
        name=task['name']
        if name in scopes:
            task.update(status='已实现',implementation_scope=scopes[name],
                        evidence=list(dict.fromkeys(task['evidence']+['full-cpu-progress.json'])))
        elif name=='b3.row17.spatial_padding':
            task.update(status='阻塞',implementation_scope='真实Conv3d CPU确认参数/网格冲突；configure写前拒绝',
                blocked_reason='padding15导致2×2，批准范围要求1×1；待负责人决定，不自行裁剪或改参数',
                evidence=['full-cpu-progress.json','../../experiments/b3_full_20261205/test_vision.py'])
        elif '.visual_' in name:
            task.update(status='已实现',implementation_scope='真实Conv3d私有操作数/输出接线，几何及参数字节CPU；A2视觉实例待测',
                evidence=['full-cpu-progress.json'])
        elif name.startswith('b3.row14.') and task['status']!='代表项实测通过':
            task.update(status='已实现',implementation_scope='token/head与INT4/FP8设备数学CPU；pre档私有恒等旋转参考CPU；完整A2待测',
                        evidence=['full-cpu-progress.json'])
        elif task['kind']=='generic':
            task.update(status='CPU 通过',implementation_scope='20项数学原语CPU；activation/KV/logits有代表路由CPU，完整正式入口与20项A2待测',
                        evidence=['full-cpu-progress.json'])
        if task['kind']=='framework' and name=='TP通用':
            task.update(status='CPU 通过',implementation_scope='实际成员集合、非连续rank、4rank模拟、缺rank拒绝；TP2新候选待测',
                        evidence=['full-cpu-progress.json'])
        if task['kind']=='framework' and name in ('能力缓存','两种模式','并发'):
            task.update(status='CPU 通过',implementation_scope='完整候选控制入口：单次缓存、启动模式、并发入口/取消排空、部分rank拒绝与暂停归属CPU；A2待测',
                        evidence=['full-cpu-progress.json'])
        if task['kind']=='framework' and name=='非有限值结构化返回':
            task.update(status='代表项实测通过',implementation_scope='23试点全部8请求结构化非有限返回、服务存活、恢复精确；完整候选待测',
                        evidence=['second-window-review.json','pilot-nll-review.json'])
    state['next_step']='补完整控制入口/两种模式/队列执行器；Native编译和无设备检查后开启文本候选窗口；padding冲突待负责人决定'
    state['current_activity']='FULL_CANDIDATE_IMPLEMENTATION_CPU'
    state['active_window']={}
    (HERE/'pilot-state.json').write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    update()


if __name__=='__main__':refresh()
