"""Apply the current review to editable plans; retain frozen evidence unchanged."""
import collections
import hashlib
import json
from pathlib import Path

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
def read(p):return json.loads(p.read_bytes())
def write(p,s):p.write_text(s,encoding='utf8',newline='\n')
def store(p,v):write(p,json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def main():
    p=OUT/'corrected-demo/typical-rows.json';plan=read(p)
    extras=plan['additional_variants']
    row7=next(r for r in plan['rows'] if r['row']==7)
    if row7['mechanism']=='external.module_input_gain':
        extras.append(dict(row7,role='SECONDARY_VARIANT'))
    plan['rows']=[dict(row=7,mechanism='external.mlp_output_rows',profile='text_1024_tokens4',
                      display='NLL/PPL 与回答对比',reason='选中 token 的 MLP 输出行置零，复现贡献丢失',
                      status='AWAIT_MLP_SCREENSHOT_DEMO',coverage_kind='现象代理') if r['row']==7 else
                 dict(row=28,mechanism=None,status='NOT_IMPLEMENTED',display=None,
                      reason='denominator_replay 未完成；合法 query32 分区归第 35 行',counted_as_covered=False)
                 if r['row']==28 else r for r in plan['rows']]
    store(p,plan)
    counts=dict(rows=len(plan['rows']),primary_mechanisms=sum(bool(r.get('mechanism')) for r in plan['rows']),
                distinct_primary_mechanisms=len({r['mechanism'] for r in plan['rows'] if r.get('mechanism')}),
                row28_counted_as_covered=False,description_variants=49,
                note='截图计划数；正式测试状态保留逐项记录')
    store(OUT/'coverage-counts.json',counts)
    ledger=ROOT/'docs/worker_core_v1/q38_a2_full_20261201/v1-ledger-scope-D032.json'
    store(OUT/'ledger-errata.json',dict(source=str(ledger.relative_to(ROOT)),source_sha256=hashlib.sha256(ledger.read_bytes()).hexdigest(),
        rows=[dict(row=6,current_description='位置索引达到 4096 时截为 4095，使 RoPE 使用错误位置；8K 部署',
                   correction='旧 22.wrong_row 映射摘要已过时；不是故障库原始条目的替代原文'),
              dict(row=28,status='NOT_IMPLEMENTED',current_description='分母重复贡献 denominator_replay 未完成',
                   correction='query_partition_proxy 仅计第 35 行'),
              dict(row=39,mechanism='39.matmul_range',coverage_kind='现象代理',effect='数值偏差，不产生 NaN/Inf'),
              dict(row=41,mechanism='41.tail_column',status='MAPPING_DECISION_FOUND_ORIGINAL_NOT_FOUND',
                   correction='D032 台账 qualification_boundary 已废止 41→20；original 仍是旧摘要。原始库条目未找到')]))
    write(OUT/'coverage-review.md',f'''# 映射勘误

|库行|本轮结论|截图与报告|
|---|---|---|
|6|当前实现按 4096 阈值截断 RoPE 位置；旧 22.wrong_row 摘要过时|采用当前实现说明，旧原文保留|
|7|主变体为 external.mlp_output_rows；投影输入增益为第二变体|主变体重新实跑，既有增益效果单独保留|
|28|denominator_replay 未实现|移出覆盖数和截图计划；query32 仅计第 35 行|
|39|39.matmul_range 拒绝非有限结果|现象代理：数值偏差，不产生 NaN/Inf|
|41|已找到采用 41.tail_column 的后续决定；未找到更早的库原始条目|按尾列扰动说明，原文核对保持待补|

## 第 41 行核查

`v1-ledger-scope-D032.json` 的 `qualification_boundary` 写明“负责人本轮明确映射41.tail_column；旧台账41→20作废”。同一记录的 `original` 仍保留旧的 20.buffer_substitute 摘要。

本地存档 `D:/CodexArchives/20261201/fault-library-record-6f7f5108/故障库逐行说明_原文.txt` 第 41 行也是这份摘要，且注明根因、定位和修复原文缺失。因此可以确认后续映射决定，不能据此认定原故障库文字已核实。源码/台账位置及 SHA 见 ledger-errata.json。

## 统计

41 行计划中有 {counts['primary_mechanisms']} 行指定主变体，去重后 {counts['distinct_primary_mechanisms']} 个主变体；49 项说明仍保留。第 28 行不计覆盖。逐项状态及汇总见 typical-rows.json 和 coverage-counts.json。

## 显示分类

原机理复现：在真实位置复现对应的计算或写入机理。机理模拟：在真实位置施加构造性变换。现象代理：复现目标现象。49 项归类见 descriptions.md，内部 coverage.type 保留在 JSON。

## 报告口径

NLL 基线/故障值取同前缀 teacher-forcing 的参考位置均值，PPL 为其指数；变化列分别为差值和比值。与原摘要逐项校验，缺值显示“—”。非有限值按各 rank 的 logits 原件计数。SHA、位置及详细边界留在 JSON。
''')
    # Existing row18 manual already contains the complete four-token sequence.
    manual=(OUT/'corrected-demo/manual/row18.md').read_text(encoding='utf8')
    manual=manual.replace('库行 18：18.api_half','库行 7：MLP 行贡献丢失').replace('18.api_half','external.mlp_output_rows').replace('manual-row18','manual-row7-mlp')
    start=manual.index('一次安装配置')
    manual='# 库行 7：MLP 行贡献丢失\n\n主变体 `external.mlp_output_rows`，text profile。先用 show 确认当前服务配置，再按顺序执行基线、注入、故障、clean、健康检查。\n\n'+manual[start:]
    write(OUT/'corrected-demo/manual/row7.md',manual)
    report=OUT/'corrected-demo/report-draft.md'
    text=report.read_text(encoding='utf8')
    marker='<!-- latest-coverage -->'
    if marker in text:text=text.split(marker)[0]
    write(report,text.rstrip()+f'\n\n{marker}\n\n## 当前截图计划勘误\n\n第 7 行主变体改为 MLP 行置零；上表投影增益数值保留为第二变体。第 28 行分母重复贡献未实现，不计覆盖；query32 只计第 35 行。第 39 行为有限精度偏差代理。第 6、41 行与当前统计见 [映射勘误](../coverage-review.md)。\n')

if __name__=='__main__':main()
