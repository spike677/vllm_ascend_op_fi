"""Render the review table from design records; never imports product code."""
import json
from pathlib import Path


def render(folder):
    doc = json.loads((folder / 'variants.json').read_bytes())
    lines = [
        '# B.3 修订改写表：按库行定义强效果配方', '',
        '依据负责人附件 df1c5e66（2026-12-05）：修订表基本同意，落实方向、全层范围、新旧命令和非有限API四项调整后准备试点。尚未上卡或登记。', '',
        f"保留 {doc['b2_mapping_count']} 条 B.2 历史映射，使用 {doc['proposed_b3_recipe_count']} 个新名字。库行20的三个旧整数位宽档合并已获同意。B.2 名字、证据、登记保留；新名不作为旧名的静默别名。黄区重新合入CFE时见 [新旧名对照](name-migration.md)。", '',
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
            r['expected_effect']+'；'+r['semantic_relation']+'<br>条件：'+r['short_request_limit']+('<br>方向：'+r['direction_decision'] if r.get('direction_decision') else ''),
        ]
        lines.append('| '+' | '.join(c.replace('|','/').replace('\n','<br>') for c in columns)+' |')
    lines += ['',
        '第28/35行：新候选是 Attention 分母重复的输出效果代理（N/(64D)），不是现有 query32 已实现强效果，更不是 Native 内部 tiling 的证明。第31行传参错误改为指数数值编码错误；第19行同时加强归约精度；这些语义变化已逐项列明，不能沿用 B.2 的原理或资格描述。', '',
        '强效果判定：固定工作负载的4/8 token实际回答发生变化，或证明注入导致非有限 logits；同时服务可用、恢复精确、审计归零。NLL/PPL 仅补充，不替代这一判定。单轮是试点筛选，不据此宣称统计稳定性；最终配方需独立 acceptance 验证。', '',
        '非持久类优先全部已审同类站点。未达标先扩到全部合法层，再加强同类参数；持久类每次扩层先核算预算。不得直接以“仅logits变化”收口，也不把所有失败改成NaN。第6/10/24行和视觉保留其真实触发条件。', '',
        'B.2 原件SHA、源码路径/哈希、新参数及未测字段见 [variants.json](variants.json)。第8/13的V4、第33以及不在49历史集合内的其他实现不借此增加。',
    ]
    return '\n'.join(lines)+'\n'


def migration(folder):
    doc = json.loads((folder/'variants.json').read_bytes())
    lines = ['# B.3 发布说明附表：B.2旧名 → B.3新名', '',
             '本表供黄区重新合入CFE，49条旧名映射到47个新名。当前只是待发布版本的迁移说明，不是已发布产品目录。', '',
             '用户仍使用 `dcat "show/inject/query/clean <名称>"`，但名称改为右列；不能称命令完全不变。B.2旧资格不授予B.3新配方，旧版CFE和证据先备份保留，不做静默别名。', '',
             '合入时：锁定最终B.3 wheel/配方/登记SHA → 备份现有CFE并记SHA → 按右列去重生成47个新section → 检查新名/参数冲突 → list/show逐项核对 → 用正式入口执行五项试点/后续验收。未经发布不把此表直接切到运行服务。', '',
             '| 库行 | B.2旧名 | B.3新名 |', '|---|---|---|']
    for r in doc['rows']:
        ids='/'.join(str(c['row']) for c in r['library_coverage'])
        lines.append(f"| {ids} | `{r['mechanism']}` | `{r['b3_name']}` |")
    lines += ['', '库行20的 `20.operator_input_precision_transform`、`.bits4`、`.bits2` 共用 `b3.row20.visual_operand_quant`，只生成一个新section；`.to_fp16`仍是独立cast配方。', '',
              '第17行幅值代理新名为 `b3.row17.visual_output_gain`，不再使用前稿未发布的 `visual_output_loss`。截图/报告注明实际版本和固定配方，不能把旧图标成B.3结果。']
    return '\n'.join(lines)+'\n'


if __name__ == '__main__':
    folder = Path(__file__).resolve().parent
    (folder/'variants.md').write_text(render(folder), encoding='utf8', newline='\n')
    (folder/'name-migration.md').write_text(migration(folder), encoding='utf8', newline='\n')
