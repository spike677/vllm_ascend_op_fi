"""Render the per-item task table from pilot-state.json; never infer a pass."""
import collections
import datetime
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ALLOWED = ('未开始', '已实现', 'CPU 通过', '代表项实测通过', '本组已铺开', '验收登记通过', '阻塞')


def initial_tasks():
    variants = json.loads((HERE / 'variants.json').read_bytes())['rows']
    by_name = {}
    for variant in variants:
        name = variant['b3_name']
        group = ('8K' if name.startswith('b3.row6.') else '通信' if name.startswith('b3.row38.') else
                 'B8' if name == 'b3.row10.batch_scale_crowding' else
                 '视觉' if '.visual_' in name or '.spatial_padding' in name else '文本')
        row = by_name.setdefault(name, dict(name=name, old_names=[], group=group,
            kind='library', screenshot='是', status='未开始', implementation_scope='',
            result={}, blocked_reason='', evidence=[], screenshot_ready=False))
        row['old_names'].append(variant['mechanism'])
    assert len(by_name) == 47
    generic_modes = {'weight': ['bitflip_sign', 'zero', 'random', 'precision'],
        'activation': ['bitflip_sign', 'bitflip_exponent', 'zero', 'nan', 'inf', 'random', 'precision'],
        'kv': ['bitflip_sign', 'bitflip_exponent', 'zero', 'nan', 'random', 'precision'],
        'logits': ['nan', 'inf', 'random']}
    for target, modes in generic_modes.items():
        for mode in modes:
            name = f'generic.{target}.{mode}'
            by_name[name] = dict(name=name, old_names=[], group='文本', kind='generic',
                screenshot='未指定', status='已实现', implementation_scope='数学原语；完整产品路由待接入',
                result={}, blocked_reason='', evidence=['../../fault_injection/b3/generic.py',
                '../../experiments/b3_full_20261205/test_generic.py'], screenshot_ready=False)
    rows = list(by_name.values())
    for index, row in enumerate(rows, 1):
        row['id'] = f'F{index:02}'
    framework = [
        ('位置表', 'CPU 通过', '五项试点一次语义扫描；67项完整角色表待补'),
        ('分发点', 'CPU 通过', '试点预装193个瞬态、48个KV分发点；全量待补'),
        ('批量配置', '代表项实测通过', '单RPC配置6个试点配方；67项未测'),
        ('能力缓存', 'CPU 通过', '试点缓存与身份变化拒绝通过；完整CLI待补'),
        ('两种模式', '已实现', '日常试点；正式验收证据模式待接入'),
        ('非有限值结构化返回', 'CPU 通过', '逐rank归因/有效JSON已实现；23实机进行中'),
        ('TP通用', '未开始', '当前试点TP2；新N-rank实现与四rank CPU待补'),
        ('并发', '未开始', '当前试点串行；B8与多请求跳过待补'),
        ('卡死处理', '已实现', '当前服务器断点执行；完整诊断/清理/暂停门禁待补'),
    ]
    for i, (name, status, scope) in enumerate(framework, 1):
        rows.append(dict(id=f'P{i:02}', name=name, old_names=[], group='框架', kind='framework',
            screenshot='否', status=status, implementation_scope=scope, result={}, blocked_reason='',
            evidence=['b3-plan.md'], screenshot_ready=False))
    return rows


def cell(value):
    return str(value).replace('|', '\\|').replace('\n', '<br>')


def update():
    path = HERE / 'pilot-state.json'
    state = json.loads(path.read_bytes())
    if 'tasks' not in state:
        state['tasks'] = initial_tasks()
        first = json.loads((HERE / 'first-window-review.json').read_bytes())
        for n in (2, 18):
            name = 'b3.row2.weight_requant' if n == 2 else 'b3.row18.norm_output'
            task = next(t for t in state['tasks'] if t['name'] == name)
            evidence = next(r for r in first['rows'] if r['row'] == n)
            task.update(status='代表项实测通过', implementation_scope='试点开发身份，非正式产品/登记',
                result=dict(effect='短回答异常；八请求恢复逐位一致；审计零',
                    inject_seconds=evidence['inject_seconds'], clean_seconds=evidence['clean_seconds'],
                    fault_tokens_per_second=evidence['end_to_end_tokens_per_second']),
                evidence=['first-window-review.json', 'range-comparison.json', 'pilot-originals.json'])
        for name in ('b3.row3.activation_precision', 'b3.row14.key_integer_quant.token_post',
                     'b3.row23.nonfinite_projection'):
            task = next(t for t in state['tasks'] if t['name'] == name)
            task.update(status='CPU 通过', implementation_scope='44项试点CPU；w09实机进行中',
                        evidence=['../../experiments/b3_pilot_20261205/runtime.py'])
    rows = state['tasks']
    assert collections.Counter(r['kind'] for r in rows) == dict(library=47, generic=20, framework=9)
    assert len({r['id'] for r in rows}) == len(rows)
    assert all(r['status'] in ALLOWED for r in rows)
    now = datetime.datetime.now(datetime.timezone.utc)
    state['updated_utc'] = now.isoformat()
    state['task_counts'] = dict(collections.Counter(r['status'] for r in rows))
    state['task_counts_by_kind'] = {kind:dict(collections.Counter(r['status'] for r in rows if r['kind']==kind))
                                   for kind in ('library','generic','framework')}
    state['auto_freeze_allowed'] = False
    state['latest_switch_allowed'] = False
    state['morning_report_local'] = '2026-12-06T07:30:00+08:00'
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    local = now.astimezone(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')
    lines = ['# B.3 逐项任务表', '', f'更新：{local}。窗口：`{state.get("active_window", {}).get("root", "无")}`；状态：{state.get("active_window", {}).get("phase", "无活动窗口")}。',
        f'队列：{state.get("active_window", {}).get("queue_phase", "待同步")}；当前项：{state.get("active_window", {}).get("current_item", "待同步")}。',
        f'下一步：{state.get("next_step", "待更新").rstrip("。")}。', '',
        '47项库配方、20项通用能力、9项框架任务。状态直接来自 pilot-state.json；开发试点通过不等于最终身份登记。',
        'c21/c22 分工及回退规则：[决策日志](decisions-20261206-rc1.md)。第26行整块写入，c22补跑20/41；失败用c21。',
        '分类统计：'+json.dumps(state['task_counts_by_kind'],ensure_ascii=False)+'。',
        ('负责人已批准满足检查后冻结文本 B.3-rc1；不切 LATEST。截图条件：冻结身份、日常模式经 dcat/CFE 实测通过；验收登记另行补做。'
         if state.get('freeze_authority', {}).get('version') == 'B.3-rc1 text only' else
         '不自动冻结、不打标签、不切LATEST。截图需要正式入口和演示资料就绪；当前 screenshot_ready 逐项记录。'), '',
        '| 编号 | 新名 / B.2旧名 | 组 | 截图需要 | 状态 / 实现范围 | 实测结果 | 阻塞原因 | 证据 |',
        '|---|---|---|---|---|---|---|---|']
    for r in rows:
        result = r['result']
        description = result.get('effect', '未取得')
        if result.get('measurement_enabled'):description += '；下列速率含完整logits采集'
        for key, label in [('inject_seconds', 'inject'), ('clean_seconds', 'clean'),
                           ('baseline_tokens_per_second', '基线token/s'), ('fault_tokens_per_second', '故障token/s')]:
            if result.get(key) is not None:
                description += f'；{label}={result[key]:.3f}'
        evidence = '<br>'.join(f'[{Path(p).name}]({p})' for p in r['evidence']) or '—'
        values = [r['id'], r.get('public_name',r['name'])+'<br>'+r['name']+'<br>'+('<br>'.join(r['old_names']) or '—'), r['group'],
                  r['screenshot'], r['status']+'；'+r['implementation_scope'], description,
                  r['blocked_reason'] or '—', evidence]
        lines.append('| '+' | '.join(cell(x) for x in values)+' |')
    lines += ['', '晨报按 screenshot_ready、实测状态及 blocked_reason 汇总“可以截图 / 还不能截 / 阻塞”，不从计划倒推已完成。', '']
    (HERE / 'b3-tasks.md').write_text('\n'.join(lines), encoding='utf8')
    print(json.dumps(dict(tasks=len(rows), counts=state['task_counts']), ensure_ascii=False))


if __name__ == '__main__':
    update()
