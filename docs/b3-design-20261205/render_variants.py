"""Render the review table from design records; never imports product code."""
import json
from pathlib import Path


def render(folder):
    doc = json.loads((folder / 'variants.json').read_bytes())
    lines = [
        '# B.3 修订改写表：按库行定义强效果配方', '',
        '依据负责人附件 6befd6c3（2026-12-05）。两模式和快速路径已同意；本表为修订设计，待审阅后进入四项试点。尚未实现、上卡或登记。', '',
        f"保留 {doc['b2_mapping_count']} 条 B.2 历史映射；拟使用 {doc['proposed_b3_recipe_count']} 个新名字。库行20的三个旧整数位宽档合并成一个固定强配方，其余历史行均保留映射。这个去重方案随本表审阅，不代表最终登记项数已批准减少。B.2 名字、证据、登记不改；新名不作为旧名的静默别名。", '',
        '选点规则、预算公式和逐次增强流程见 [scope-policy.md](scope-policy.md)。表内快照是每 rank 的公式和上限；实际字节及耗时尚无 B.3 实测，JSON 中为 null。范围均在 inject 前固化到 recipe SHA；不按回答内容自动扩大。', '',
        'E：私有瞬态替换，恢复快照0，另有工作区；W：持久权重；K：请求KV；L：有真实原地/异步租约。W/K/L 快照先按64 MiB/rank预算，工作区上限256 MiB/rank，含所有派生副本和实际物理区域；不是允许少备份。估算不是通过标准或超时门限。', '',
        '| 库行 / B.2 历史名 → B.3 新名 | B.2 实现 → 加强参数 | 固定作用范围 | 快照 / inject估算（每rank） | 预期效果、语义和触发条件 |',
        '|---|---|---|---|---|',
    ]
    for r in doc['rows']:
        coverage = '/'.join(str(c['row']) for c in r['library_coverage'])
        budget = r['resource_budget_per_rank']
        columns = [
            f"库行{coverage}<br>`{r['mechanism']}` → `{r['b3_name']}`",
            r['b2_implementation']+'<br>**'+r['b3_fixed_parameters']+'**<br>'+r['strengthening'],
            r['b3_scope'],
            f"{r['resource_class']}；{r['snapshot_formula_per_rank']}；上限{budget['snapshot_cap_mib']} MiB；{budget['inject_seconds']}",
            r['expected_effect']+'；'+r['semantic_relation']+'<br>条件：'+r['short_request_limit'],
        ]
        lines.append('| '+' | '.join(c.replace('|','/').replace('\n','<br>') for c in columns)+' |')
    lines += ['',
        '第28/35行：新候选是 Attention 分母重复的输出效果代理（N/(64D)），不是现有 query32 已实现强效果，更不是 Native 内部 tiling 的证明。第31行传参错误改为指数数值编码错误；第19行同时加强归约精度；这些语义变化已逐项列明，不能沿用 B.2 的原理或资格描述。', '',
        '强效果判定：固定工作负载的4/8 token实际回答发生变化，或证明注入导致非有限 logits；同时服务可用、恢复精确、审计归零。NLL/PPL 仅补充，不替代这一判定。单轮是试点筛选，不据此宣称统计稳定性；最终配方需独立 acceptance 验证。', '',
        '若首个配方未达标，记录完整原件并按预定范围/参数顺序迭代；不得直接以“仅logits变化”收口，也不把所有失败改成NaN。第6/10/24行和视觉保留其真实触发条件。', '',
        'B.2 原件SHA、源码路径/哈希、新参数及未测字段见 [variants.json](variants.json)。第8/13的V4、第33以及不在49历史集合内的其他实现不借此增加。',
    ]
    return '\n'.join(lines)+'\n'


if __name__ == '__main__':
    folder = Path(__file__).resolve().parent
    (folder/'variants.md').write_text(render(folder), encoding='utf8', newline='\n')
