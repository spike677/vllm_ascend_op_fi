"""Generate current status from pinned review evidence, never executor totals.

The index records evidence identities and owner decisions, not computed PASS.
Historical raw evidence is not re-reviewed by this tool. A missing/mutated
review invalidates generation instead of silently retaining its old count.
"""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / 'docs/v1.1-20261206/entry-audit-20261207'


def read_sources(root, index):
    result = {}
    for name, sha in index['sources'].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.parent.resolve()):
            raise ValueError('EVIDENCE_PATH_OUTSIDE_DOCS:' + name)
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError('EVIDENCE_SHA_CHANGED:' + name)
        result[name] = json.loads(raw)
    return result


def reviewed_result(review, name):
    if review.get('status') != 'PASSED':
        return None
    row = review.get('results', {}).get(name)
    if not isinstance(row, dict) or row.get('status') != 'PASSED':
        return None
    if row.get('baseline_restored_equal') is not True or row.get('full_logits_equal_to_c22') is not True:
        return None
    # The independent review owns recipe-specific counter rules, including
    # legitimate non-owning vocabulary ranks. Do not replace them with a sum.
    if not review.get('raw_manifest_sha256') or not review.get('source_manifest_sha256'):
        raise ValueError('REVIEW_IDENTITY_MISSING:' + name)
    return row


def generate(index, sources):
    entries = index['names']
    names = [r['public_name'] for r in entries]
    catalog_names = {r['public_name'] for r in sources[index['catalog']]['recipes']}
    if len(names) != len(set(names)) or set(names) != catalog_names:
        raise ValueError('PUBLIC_NAME_SET_MISMATCH')
    daily = sources[index['functional']]
    if {r['name'] for r in daily['records']} != set(names):
        raise ValueError('FUNCTIONAL_NAME_SET_MISMATCH')
    functional = sorted(r['name'] for r in daily['records'] if r['functional_daily_passed'] is True)
    cumulative, single, candidate_ids, rows = [], [], set(), []
    for entry in entries:
        name = entry['public_name']
        historical = sources.get(entry.get('historical_evidence'), {})
        current = sources.get(entry.get('evidence'), {})
        old_result, result = reviewed_result(historical, name), reviewed_result(current, name)
        if old_result is not None:
            cumulative.append(name)
        if result is not None:
            single.append(name)
            candidate_ids.add(current['source_manifest_sha256'])
        rows.append(dict(**entry, historical_contract_passed=old_result is not None,
                         single_candidate_passed=result is not None, result=result,
                         qualification_granted=False))
    if len(candidate_ids) != 1:
        raise ValueError('SINGLE_CANDIDATE_IDENTITY_MIXED_OR_MISSING')
    gap = sources[index['qwen4']]['rows']
    if {r['public_name'] for r in gap} != set(names):
        raise ValueError('QWEN4_NAME_SET_MISMATCH')
    groups = {k: [] for k in ('C36', 'C37', 'role_mapping', 'new_mechanisms', 'Native', 'model_prerequisites')}
    runtime_reasons = {}
    for row in gap:
        name, reason = row['public_name'], row['runtime_reason']
        runtime_reasons.setdefault(reason, []).append(name)
        if 'FOUNDATION_UNPROVEN' in reason:
            groups['C36'].append(name)
            groups['C37'].append(name)
        if row.get('role_ids'):
            groups['role_mapping'].append(name)
        family = row.get('family', '')
        if 'native' in family.lower() or any(x.startswith('native') for x in row.get('fixed_layer', [])):
            groups['Native'].append(name)
        if reason != 'FOUNDATION_UNPROVEN':
            groups['model_prerequisites'].append(name)
        # Secondary adaptation questions only; these are not newly observed
        # runtime rejection codes and do not authorize different recipes.
        if any(x in family.lower() for x in ('kv', 'rope', 'weight')):
            groups['new_mechanisms'].append(name)
    historical_window = sources[index['latest_window']]['state']
    daily_plan=sources.get(index.get('daily_plan_state'),{})
    window = daily_plan.get('window') or historical_window
    readonly = sources.get(index.get('readonly_window_state'), {})
    if readonly.get('window', {}).get('started_at', '') > window.get('started_at', ''):
        window = readonly['window']
    representative_plan=sources.get(index.get('step3_plan'),{})
    step3_names=sorted(r['public_name'] for r in representative_plan.get('rows',[])) or sorted(single)
    closed = window.get('window_closed') is True and window.get('isolation_removed') is True
    open_names=0 if closed or window.get('read_only') else window.get('available_names')
    state = dict(schema='dcat.generated-current-state.v1', generated_by='tools/generate_current_evidence_state.py',
        evidence_index='current-evidence-index.json', historical_snapshot=index['historical_snapshot'],
        as_of=window.get('ended_at', window.get('heartbeat')), directives=index['directives'],
        reporting_counts=dict(functional_historical=len(functional), cumulative_contract_historical=len(cumulative),
            single_ca63_historical=len(single), V0_planned=len(step3_names), V0_completed=0,
            current_deployment_open_names=open_names, total_public_names=len(names)),
        functional=dict(names=functional, source_manifest_sha256=daily['source_manifest_sha256'],
            as_of=daily['updated_utc'], criterion='historical reviewed daily function; not L3',
            evidence=index['functional'], raw_reviews_reverified_this_run=False),
        cumulative_contract=dict(names=sorted(cumulative), criterion='per-name independent review PASS, c22 equality and exact recovery'),
        single_candidate=dict(candidate='ca63', source_manifest_sha256=next(iter(candidate_ids)),
            names=sorted(single), criterion='one candidate, independently reviewed complete cycles'),
        V0=dict(status=index['directives'].get('V0','MANUAL_START_ONLY'), names=step3_names, completed=[], automation_enabled=False,
            representative_plan=index.get('step3_plan'),
            proposed_after_daily_design_approval=representative_plan.get('proposed_after_daily_design_approval'),
            standalone_run=False if index['directives'].get('V0')=='MERGED_INTO_V3_STEP3' else None,
            scope_note='V3 step 3 validates the combined driver and candidate configuration; ca63 reruns only failed items for attribution.'
                if index['directives'].get('V0')=='MERGED_INTO_V3_STEP3' else 'Owner manual start required.'),
        current_window=dict(**window, open_names=open_names),
        qwen4=dict(runtime_reasons=runtime_reasons, component_groups=groups,
            group_semantics='overlapping dependencies; C36/C37 unresolved, C23/C38 reuse unproven; secondary groups are review scope, not observed additional rejection'),
        phase_reports={phase:dict(evidence=path,report=sources[path])
                       for phase,path in index.get('phase_reports',{}).items()},
        qualification_granted=False)
    if index.get('p3_core_state'):
        state['p3_core']=sources[index['p3_core_state']]
    if readonly:
        state['readonly_window'] = readonly
    if index.get('daily_plan_state'):
        state['daily_plan']=sources[index['daily_plan_state']]
        state['as_of']=state['daily_plan']['updated_at']
        state['prior_window_as_of']=historical_window.get('ended_at',historical_window.get('heartbeat'))
    if window.get('read_only'):
        moment=window.get('heartbeat',window.get('started_at'))
        state['as_of']=(datetime.fromtimestamp(moment,timezone(timedelta(hours=8))).isoformat()
                        if isinstance(moment,(int,float)) else moment)
    return state, dict(schema='dcat.generated-progress.v1', generated_by=state['generated_by'],
        as_of=state['as_of'], total_public_names=len(names), current_open_names=open_names, rows=rows)


def markdown(state, progress):
    lines = ['# 当前证据对账（自动生成）', '', '生成器：`tools/generate_current_evidence_state.py`。输入SHA见 `current-evidence-index.json`。',
             '', '这是已归档证据的汇总，不替代原件复审；状态时点：' + str(state['as_of']), '',
             '| 口径 | 数量 | 判据 |', '|---|---:|---|',
             f"| 历史功能 | {len(state['functional']['names'])}/65 | c23-r2日常功能复核，统计时点 {state['functional']['as_of']} |",
             f"| 历史契约累计 | {len(state['cumulative_contract']['names'])}/65 | 各候选逐项独立复核 |",
             f"| ca63单包历史回归 | {len(state['single_candidate']['names'])}/61 | 同一包的完整循环及c22逐位对照 |",
             (f"| 升级后验证 | 0/{len(state['V0']['names'])}，待 V3 第 3 步 | 已取消单独 V0；代表项范围见计划，完整61项留到交付候选 |"
              if state['V0']['status']=='MERGED_INTO_V3_STEP3' else
              '| 旧 V0/V3 计划 | 已由 P1–P4 替代 | 无定时任务，历史61项清单保留 |' if state.get('daily_plan') else
              '| 升级后V0 | 0/61，未启动 | 仅负责人手动开启；不是61项失败 |'),
             f"| 当前部署可开启 | {state['reporting_counts']['current_deployment_open_names']}/65 | 最新窗口已关闭时为0；按上列时点 |", '',
             '功能通过但契约累计未通过：' + ', '.join(sorted(set(state['functional']['names']) - set(state['cumulative_contract']['names']))), '',
             '历史功能依据为已存档复核汇总；其中引用的两个原始review文件本次尚未重新取得，不能宣称本次重新复核了原始数值。', '',
             '## Qwen4公共组件（重叠集合，不相加）', '']
    for group, names in state['qwen4']['component_groups'].items():
        lines.extend([f'### {group}（{len(names)}项）', '', ', '.join('`'+n+'`' for n in sorted(names)), ''])
    lines.extend(['C36/C37是共同待证明项；C23/C38只拟复用，仍须现场验证。角色、新机制、Native是后续审查范围，不能解释为已经观察到额外拒绝。', '',
                  '## 逐项集合', '', '| 名字 | 历史功能 | 契约累计 | ca63 |', '|---|---|---|---|'])
    for row in progress['rows']:
        n=row['public_name']
        lines.append(f"| {n} | {'通过' if n in state['functional']['names'] else '未通过'} | {'通过' if row['historical_contract_passed'] else '未通过'} | {'通过' if row['single_candidate_passed'] else '不在61项通过集合'} |")
    if state.get('daily_plan'):
        plan=state['daily_plan'];cpu=plan['tests']['cpu']
        current=['## 当前 P1–P4', '',
            'P1：'+plan['status']+'；固定候选 '+plan['candidate']['name']+'。',
            f"CPU：{cpu['tests']} 项，失败 {cpu['failures']}，错误 {cpu['errors']}，跳过 {cpu['skipped']}（服务依赖需镜像内补验）。",
            'P2：'+next(s['status'] for s in plan['steps'] if s['id']=='P2')+('；P3 核心已接入独立开发候选并通过 CPU/双镜像无设备检查，NPU 待验证。' if state.get('p3_core') else '；P3 离线规则表已生成，未接入固定候选、未做试注入。'),
            '下一步：'+plan['next_action'], '',
            '下文 V3/V0 数字保留为历史计划和原件记录，当前执行已由 P1–P4 替代。', '']
        lines[2:2]=current
    if state.get('current_window', {}).get('read_only'):
        window = state['current_window']
        lines[2:2]=['## 当前只读窗口', '',
            'Qwen4 三通道：'+window['status']+'；开始于 '+window['started_at']+'。',
            '不安装注入产品，不计入可开启项；独立复核和真实缺口表在归档后生成。', '']
    return '\n'.join(lines)+'\n'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--check', action='store_true');args=parser.parse_args()
    index=json.loads((DOCS/'current-evidence-index.json').read_bytes())
    state, progress=generate(index,read_sources(DOCS,index))
    outputs={'implementation-state.json':json.dumps(state,ensure_ascii=False,indent=2)+'\n',
             'a2-65-progress.json':json.dumps(progress,ensure_ascii=False,indent=2)+'\n',
             'current-evidence-summary-20261209.md':markdown(state,progress)}
    for name,text in outputs.items():
        path=DOCS/name
        if args.check:
            if not path.exists() or path.read_text(encoding='utf-8')!=text:
                raise ValueError('GENERATED_STATE_STALE:'+name)
        else:path.write_text(text,encoding='utf-8')
    print(json.dumps(state['reporting_counts'],ensure_ascii=False))


if __name__=='__main__':main()
