"""Produce the owner's morning snapshot from per-item records, never a freeze."""
import collections
import datetime
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def render():
    state=json.loads((HERE/'pilot-state.json').read_bytes());tasks=state['tasks']
    now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))
    ready=[t for t in tasks if t.get('screenshot_ready')]
    blocked=[t for t in tasks if t['status']=='阻塞']
    remaining=[t for t in tasks if t['kind']!='framework' and not t.get('screenshot_ready') and t['status']!='阻塞']
    registered=[t for t in tasks if t['status']=='验收登记通过']
    counts={group:dict(collections.Counter(t['status'] for t in tasks if t['group']==group))
            for group in ('文本','B8','8K','通信','视觉','框架')}
    lines=['# B.3 晨报快照', '', '时间：'+now.isoformat(timespec='seconds'),
           '依据：[逐项任务表](b3-tasks.md)，[状态原件](pilot-state.json)。不冻结、不打标签、不切 LATEST。','',
           f'可以截图：{len(ready)} 项；还不能截：{len(remaining)} 项；阻塞：{len(blocked)} 项。',
           f'67 项正式验收登记：{len(registered)}/67。开发证据不计入资格。','',
           '| 组 | 当前状态（由逐项记录汇总） |','|---|---|']
    for group,values in counts.items():lines.append('| '+group+' | '+'；'.join(k+' '+str(v) for k,v in values.items())+' |')
    lines+=['','可以截图的行：'+('、'.join(t['name'] for t in ready) or '无；尚未形成负责人确认的冻结截图版本。'),
            '还不能截的行：逐项名称、旧名、证据和未完成步骤见 b3-tasks.md；开发实测通过仍不等于截图版本已就绪。','','阻塞项：']
    lines.extend('- '+t['name']+'：'+t['blocked_reason'] for t in blocked)
    lines+=['','待负责人决定：']
    decision_names={'vision_padding15':'第17行 padding','native26_full_row':'第26行全行映射','c05_upload':'增量源码上传'}
    for key,value in state.get('pending_decisions',{}).items():
        lines.append('- '+decision_names.get(key,key)+'：'+value.get('finding','')+'；'+value.get('action',''))
    cpu=state.get('local_development_cpu',{});adapters=state.get('acceptance_trace_development',{})
    lines+=['',f"本地 CPU：{cpu.get('tests','未取得')}项，{cpu.get('status','待核对')}；验收证据接线 {adapters.get('implemented_adapters',0)}/67，尚未上卡的不计登记。",
            '验收队列尚未启动时不提供推算完成时间；先用验收代表项的实际耗时校准。','',
            '| 文本代表项 | inject/clean 秒 | 基线/故障 token/s | 测量口径 |',
            '|---|---|---|---|']
    def number(v):return '未测' if v is None else f'{v:.3f}'
    for name in ('b3.row18.norm_output','b3.row2.weight_requant','b3.row14.key_integer_quant.token_post'):
        t=next(t for t in tasks if t['name']==name);r=t.get('result',{})
        lines.append('| '+name+' | '+number(r.get('inject_seconds'))+' / '+number(r.get('clean_seconds'))+
            ' | '+number(r.get('baseline_tokens_per_second'))+' / '+number(r.get('fault_tokens_per_second'))+
            ' | '+('完整logits采集开启；不是关闭测量的日常速度' if r.get('measurement_enabled') else t['implementation_scope'])+' |')
    lines+=['','B.2 的128秒configure、92–160秒inject和约0.3 token/s仅作历史参照。B.3候选的缓存批量RPC不含最终资格和完整安装身份核对；正式日常速度尚需独立验证，不能将不同口径直接相除。']
    activity=state.get('current_activity',{});window=state.get('active_window',{})
    running='仍有队列运行' if activity.get('remote_queue_running') else '没有实机队列运行'
    released='本任务卡位隔离已撤销' if activity.get('cards_released') else '卡位释放状态见窗口原件'
    lines+=['','当前：'+running+'；'+released+'。最近窗口 '+Path(window.get('root','未知')).name+'：'+window.get('phase','未知')+'。',
            '本地准备：'+activity.get('local_preparation','见任务表')+'。',
            '下一步：'+state.get('next_step',''),'',
            '可选冻结方案仅供负责人决定：完成对应组的验证后做文本候选截图；或等全部组和67项登记完成；未完成的行继续使用已发布 B.2。当前不自动选择。','']
    path=HERE/'morning-report-20261206.md';path.write_text('\n'.join(lines),encoding='utf8')
    return path


if __name__=='__main__':print(render())
