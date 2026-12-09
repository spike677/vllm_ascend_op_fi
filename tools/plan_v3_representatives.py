"""Generate planned coverage from F's reviewed dependency catalog, not results."""
import hashlib
import json
import ast
from pathlib import Path
from component_change_impact import DOCS, impact

SELECTION = {
    '临时模块': ['norm.output_gain', 'mlp.contribution_loss'],
    '量化': ['quant.scale_overestimate', 'quant.requant_path'],
    '权重持久写入': ['weight.requant_bias', 'weight.scale_corruption'],
    'KV': ['kv.key_quant.int4.token_post', 'kv.key_quant.int4.token_pre'],
    'logits/采样': ['logits.random', 'sampling.noise_bias'],
    '通信入口': ['comm.allreduce_quant.entry'],
    'Native': ['projection.input_buffer_swap'],
}


def main():
    source = DOCS/'a2-component-model-20261209/contract-split-38.json'
    splits = json.loads(source.read_bytes())
    change = impact(files=['fault_injection/b3/runtime.py',
                           'fault_injection/b3/runner_adapters.py',
                           'fault_injection/b3/runner_control.py'])
    names = {n for r in splits for n in r['dependent_public_names']}
    selected = {n for group in SELECTION.values() for n in group}
    r1 = set()
    for filename in ('contract_b_module_window.py','contract_b_quant_cases.py'):
        tree=ast.parse((DOCS.parents[2]/'experiments/v11_20261206'/filename).read_text(encoding='utf8'))
        for node in tree.body:
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='NAMES' for t in node.targets):
                r1.update(ast.literal_eval(node.value))
    assert len(r1)==21
    assert selected <= names and len(selected) == 12
    rows = [dict(group=g, public_name=n, status='PLANNED',
                 required_contracts=[r['id'] for r in splits if n in r['dependent_public_names']])
            for g, group in SELECTION.items() for n in group]
    covered = {c for row in rows for c in row['required_contracts']}
    result = dict(schema='dcat.v3-representative-plan.v1',
        catalog_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        representative_count=len(rows), rows=rows, impact=change,
        planned_contract_coverage=sorted(covered),
        contracts_without_representative=sorted({r['id'] for r in splits}-covered),
        names_not_executed=sorted(names-selected),
        coverage_semantics='Dependency coverage only; a representative does not prove every branch of a contract or any other name.',
        full_61_required_before_delivery=True, representative_three_cycles_before_delivery=True,
        proposed_after_daily_design_approval=dict(r1_same_candidate_each_image=sorted(r1),
            total_026_names=sorted(selected|r1),overlapping_representatives=sorted(selected&r1),
            status='PENDING_APPROVAL'),
        qualification_granted=False, executed=False)
    (DOCS/'v3-026-representatives-20261209.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    lines=['# V3 第 3 步：0.26 代表项（负责人 2026-12-09 修订）', '',
           '此阶段覆盖共享代码和驱动升级的代表路径；交付候选确定后再执行完整 61 项及 L3 要求的代表项三循环。不授予 L3。', '',
           '每项仍执行基线、正式 inject、真实命中/消费、query、标准 clean、同实例完整 logits 逐位恢复、双 rank 审计。任何恢复失败停止窗口。', '',
           '| 组件 | 代表名 | 依赖契约（计划覆盖） |', '|---|---|---|']
    lines += ['| '+r['group']+' | `'+r['public_name']+'` | '+', '.join(r['required_contracts'])+' |' for r in rows]
    lines += ['', '没有代表项覆盖的契约：'+', '.join(result['contracts_without_representative'])+'。', '',
        '契约相同不代表其他名字已通过；未执行名字及 F 影响结论见同名 JSON。Prepared、视觉、B8、8K、其他 Native 和其他数值配方没有被这张表自动证明。', '',
        '按各组已验证启动配置开窗，Native 独立窗口；每窗最多 7200 秒，/home 至少 10 GiB。Native 先核对升级后 ABI/库身份，不重编、不替换旧库、不放宽准入。若不适用，保留原因并报告，不能用别的代表项掩盖。', '',
        '顺序：V3 新镜像步骤 1–2通过 → 本表 → A2 状态模型。完整回归留到最终交付候选；若之后再改共享代码，影响范围重新计算。所有行目前 PLANNED。', '',
        '后续“日常运行时准入”设计待审批：批准后，0.26 同候选对照改为 R1 全 21 项，再补本表未重合的 8 项，共 29 个不同名字；四个重合代表不重复。此处不表示实施或开窗已经开始。']
    (DOCS/'v3-026-representatives-20261209.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(json.dumps(dict(representatives=len(rows), planned_contracts=len(covered), uncovered=result['contracts_without_representative'])))


if __name__ == '__main__': main()
