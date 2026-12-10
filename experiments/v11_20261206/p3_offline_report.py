"""Generate P3 facts, parity and role-batched trial plans without devices."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import role_matcher_offline as legacy
from p3_role_rules import RuleMatcher, RULES, observe

ROOT = Path(os.environ.get('DCAT_P3_FACTS_ROOT',str(Path(__file__).resolve().parents[2])))
DOCS = Path(__file__).resolve().parents[2] / 'docs/v1.1-20261206/entry-audit-20261207'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def equivalence():
    # The unchanged comparison uses independent inventory selection and the
    # recorded target descriptors. Replace only the offline selection engine.
    original = legacy.RoleMatcher
    try:
        legacy.RoleMatcher = lambda inventory: RuleMatcher(inventory, compatibility=True)
        result = legacy.compare()
    finally:
        legacy.RoleMatcher = original
    result['resolver_source'] = 'P3 table prototype, legacy compatibility view'
    result['rule_source_sha256'] = sha(Path(__file__).with_name('p3_role_rules.py'))
    return result


def generate():
    eq = equivalence()
    inputs, models = {}, {}
    for model in ('qwen38-w05', 'qwen4-w01'):
        base = ROOT / '.codex-tmp/v2-20261209' / model
        survey_path = base / 'survey-before.json'
        survey = json.loads(survey_path.read_bytes())
        files = sorted(base.glob('capture-page-*.json'))
        events = {}
        for path in [survey_path, *files]:
            inputs[path.relative_to(ROOT).as_posix()] = sha(path)
        for path in files:
            for rank in json.loads(path.read_bytes())['ranks']:
                records = events.setdefault(rank['rank'], {})
                for event in rank['events']:
                    key = event['sequence']
                    if key in records and records[key] != event:
                        raise ValueError('CONFLICTING_CAPTURE_EVENT')
                    records[key] = event
        ranks = []
        for rank in survey['ranks']:
            number = rank['rank']; inventory = rank['model_capabilities']
            obs = observe(events.get(number, {}).values())
            matcher = RuleMatcher(inventory, obs)
            roles = [matcher.candidates(role) for role in RULES]
            declared_int8 = [dict(path=m['path'], weight_shape=m['parameters']['weight']['shape'],
                geometry=m.get('geometry', {}), observations=obs.get(m['path'], {}),
                reason='INT8 storage observed; independent DQ/QMM pair not observed', injection_allowed=False)
                for m in inventory['modules'] if (m.get('parameters', {}).get('weight') or {}).get('dtype') == 'torch.int8'
                and not obs.get(m['path'], {}).get('quant_pairs')]
            trial_groups = [dict(role=r['role'], sites=[c['path'] for c in r['candidates']],
                request_count=1, status='PLAN_ONLY', install_together=True,
                evidence_per_site=['hit', 'Consumption reader', 'numeric change'],
                diagnosis_scope='unhit or unread sites only', requires_provider_lifecycle=r['role'].startswith(('attention.', 'decoder.native_')))
                for r in roles if r['candidates']]
            ranks.append(dict(rank=number, events=len(events.get(number, {})), roles=roles,
                no_candidates=[r['role'] for r in roles if not r['candidates']],
                unconfirmed_int8_modules=declared_int8, trial_groups=trial_groups))
        models[model] = dict(ranks=ranks, injection_executed=False)
    output = dict(schema='dcat.p3.offline-rule-candidates.v1', updated_at=datetime.now(timezone.utc).isoformat(),
        equivalence=eq, models=models, inputs=inputs, rules_sha256=sha(Path(__file__).with_name('p3_role_rules.py')),
        product_resolver_switched=False, fixed_daily_candidate_changed=False, qualification_granted=False,
        limitation='Candidates are not confirmations. Readonly exact-view readers are not Consumption receipts. Quant compatibility classification is used only for old-target parity, not discovery.')
    path = DOCS / 'p3-offline-rule-candidates-20261209.json'
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    summary = dict(schema='dcat.p3.offline-rule-summary.v1', detailed_report=path.name,
        detailed_report_sha256=sha(path), equivalence_status=eq['status'], public_names=eq['public_names'],
        internal_recipes=eq['internal_recipes'], rank_recipe_rows=len(eq['rows']),
        missing_native_declarations=sum(r['missing_live_target_declaration'] for r in eq['rows']),
        models={name: [dict(rank=r['rank'], no_candidates=r['no_candidates'],
            roles=[dict(role=x['role'], candidates=len(x['candidates']), proxies=sum(c['proxy'] for c in x['candidates']),
                missing=len(x['missing'])) for x in r['roles']],
            int8_modules_without_pair=len(r['unconfirmed_int8_modules'])) for r in m['ranks']] for name,m in models.items()},
        product_integrated=False, device_confirmation=False)
    (DOCS/'p3-offline-rule-summary-20261209.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    lines = ['# P3 规则表与离线候选', '', '规则表原型独立于 daily-r1；未改固定 wheel，未执行试注入。', '',
        f"Qwen3.8 历史对照：{eq['status']}，{eq['public_names']} 个公开名、{eq['internal_recipes']} 个内部配方、{len(eq['rows'])} 条双 rank 记录。",
        '其中 4 个 Native 配方缺历史目标声明：只证明原拒绝和缺失状态一致，不能声称这些位置已逐项证明。', '',
        '实际量化候选要求同帧、同模块的 DQ 输出被 QMM 读取；旧类名仅用于历史对照，不用于新增候选准入。', '',
        '| 角色 | Qwen3.8 rank 0 候选 | Qwen4 rank 0 候选 | Qwen4 代理数 |', '|---|---:|---:|---:|']
    q38 = {r['role']: r for r in models['qwen38-w05']['ranks'][0]['roles']}
    q4 = models['qwen4-w01']['ranks'][0]
    for r in q4['roles']:
        lines.append(f"| {r['role']} | {len(q38[r['role']]['candidates'])} | {len(r['candidates'])} | {sum(c['proxy'] for c in r['candidates'])} |")
    lines += ['', 'Qwen4 无候选：' + '、'.join(q4['no_candidates']) + '。', '',
        f"Qwen4 rank 0 另有 {len(q4['unconfirmed_int8_modules'])} 个 INT8 权重模块未观测到独立 DQ/QMM 配对，保留为诊断线索。",
        '', '后续按角色批量挂候选、一次有界请求、逐位置检查命中/Consumption/变化；未命中或未读的位置再交观测器诊断。KV/Native 仍需生命周期或 ABI 适配，不能套普通输出 hook。', '',
        '置信度和 JSON 均不能授予通过。输入文件 SHA、各 rank 候选、缺失原因与试注入计划见同名 JSON。']
    (DOCS / 'p3-offline-rule-candidates-20261209.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(dict(equivalence=eq['status'], rows=len(eq['rows']), qwen4_no_candidates=q4['no_candidates'],
        qwen4_int8_without_pair=len(q4['unconfirmed_int8_modules'])), ensure_ascii=False))
    return output


if __name__ == '__main__':
    generate()
