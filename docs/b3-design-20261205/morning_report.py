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
            '还不能截的行：'+('、'.join(t['name'] for t in remaining) or '无。'),'','阻塞项：']
    lines.extend('- '+t['name']+'：'+t['blocked_reason'] for t in blocked)
    lines+=['','待负责人决定：']
    for key,value in state.get('pending_decisions',{}).items():
        lines.append('- '+key+'：'+value.get('finding','')+'；'+value.get('action',''))
    lines+=['','当前活动：`'+json.dumps(state.get('current_activity'),ensure_ascii=False)+'`。',
            '窗口：`'+json.dumps(state.get('active_window'),ensure_ascii=False)+'`。',
            '下一步：'+state.get('next_step',''),'',
            '可选冻结方案仅供负责人决定：完成对应组的验证后做文本候选截图；或等全部组和67项登记完成；未完成的行继续使用已发布 B.2。当前不自动选择。','']
    path=HERE/'morning-report-20261206.md';path.write_text('\n'.join(lines),encoding='utf8')
    return path


if __name__=='__main__':print(render())
