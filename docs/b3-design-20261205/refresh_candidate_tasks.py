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
        'b3.row19.accumulation_precision':'32段逆序、0尾数、末token全本地词表列、bias一次CPU；实机待测',
        'b3.row21.weight_scale_corruption':'全部o_proj启动absmax×64、主/派生scale恢复CPU；实机待测',
        'b3.row22.position_row_swap':'真实cos/sin缓存偏移4095、有效边界CPU；实机待测',
        'b3.row24.sampling_noise_bias':'真实probs.div_(q)私有奇数列q×65536；不改采样RNG，CPU；实机待测',
        'b3.row28.attention_denominator_proxy':'真实FIA末prefill行/64效果代理、copy到消费者CPU；实机待测',
        'b3.row30.norm_variance_over':'预装Norm输出×1/8接线；实机待测',
        'b3.row30.norm_variance_under':'预装Norm输出×8接线；实机待测',
        'b3.row31.scale_transfer_corruption':'实际QMM pertoken_scale/256；CPU；实机待测',
        'b3.row31.requant_path':'实际QMM输出以真实scale/256重量化；CPU；实机待测',
        'b3.row37.rounding_bias':'真实scale×64、floor量化；CPU；实机待测',
        'b3.row39.accumulation_range':'仅已审本地列分片QMM，末行全部列、K/64、整数参考CPU；实机待测',
    }
    for task in state['tasks']:
        name=task['name']
        if name in scopes:
            task.update(status='已实现',implementation_scope=scopes[name],
                        evidence=list(dict.fromkeys(task['evidence']+['full-cpu-progress.json'])))
        elif name.startswith('b3.row14.') and task['status']!='代表项实测通过':
            task.update(status='已实现',implementation_scope='token/head与INT4/FP8设备数学CPU；pre档私有恒等旋转参考CPU；完整A2待测',
                        evidence=['full-cpu-progress.json'])
        elif task['kind']=='generic':
            task.update(status='CPU 通过',implementation_scope='20项数学原语CPU；activation/KV/logits有代表路由CPU，完整正式入口与20项A2待测',
                        evidence=['full-cpu-progress.json'])
        if task['kind']=='framework' and name=='TP通用':
            task.update(status='CPU 通过',implementation_scope='实际成员集合、非连续rank、4rank模拟、缺rank拒绝；TP2新候选待测',
                        evidence=['full-cpu-progress.json'])
        if task['kind']=='framework' and name=='非有限值结构化返回':
            task.update(status='代表项实测通过',implementation_scope='23试点全部8请求结构化非有限返回、服务存活、恢复精确；完整候选待测',
                        evidence=['second-window-review.json','pilot-nll-review.json'])
    state['next_step']='补采样、Native、KV错写、通信与视觉接线；完整CPU后开启文本候选窗口；不自动冻结'
    state['current_activity']='FULL_CANDIDATE_IMPLEMENTATION_CPU'
    state['active_window']={}
    (HERE/'pilot-state.json').write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    update()


if __name__=='__main__':refresh()
