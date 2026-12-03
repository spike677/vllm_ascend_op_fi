"""Write the final summary only from closed, reviewed R7 records."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

from dcatpfi_tools.records import load, sha_file
from verify_p5b_delivery import require

HERE = Path(__file__).resolve().parent
DOCS = HERE.parents[1] / 'docs/worker_core_v1/q38_a2_full_20261201'


def write(records, large, tag):
    records, large = Path(records), Path(large)
    reg = records / 'registration'; status = load(reg / '49-variant-status.json')
    review = load(records / 'registration-review.json'); cli = load(large / 'review.json')
    require(status['counts'] == {'FORMAL_PASS': 49} and review['actual_new_process_runs'] == 49
            and review['binding']['status'] == 'R7_FRONTEND_BOUND_TO_OBSERVED_AUTHORITY'
            and cli['status'] == 'R7_LARGE_CLI_ORIGINALS_VERIFIED', 'FINAL_P5_B_EVIDENCE_REQUIRED')
    proof = load(HERE / 'release-11d37e51-r7-provenance.json')
    cpu = load(HERE / 'cpu-1796270536921369700.json')
    counts = json.loads(re.search(r'CPU_RESULT=(\{[^\n]+\})', cpu['output'])[1])
    install = load(HERE / 'install-11d37e51-check.json')
    require(cpu['exit_code'] == 0 and counts['failures'] == counts['errors'] == 0 and install['passed'], 'P5_B_CPU_INSTALL_REQUIRED')
    profiles = Counter(row['profile'] for row in status['items'])
    ledger = load(reg / '41-row-ledger.json')
    lines = ['# P5-B：A2 / vLLM 0.26 / Qwen3.8 正式登记交付', '',
        '**49项机制/变体/profile 的 R7 无许可新单循环及完整证据链已通过。**'
        '包含 alias15；49项不是49行故障库。41行台账中取得映射资格的行数为'
        f"{ledger['counts']['formal_rows']}，其余范围保持原状态。", '',
        '| profile | 本轮实际无许可循环 |', '|---|---:|']
    lines += [f'| {name} | {count} |' for name, count in sorted(profiles.items())]
    lines += ['', f"产品源码：`{proof['source_commit']}`。实现 SHA：`{proof['implementation_sha256']}`。",
        f"发行标签：`{tag}`；标签对应发行提交，产品源码与发行提交分列。",
        f"实测正式 authority SHA：`{sha_file(reg / 'formal-registry.json')}`。最终前端关联实测 token，未重新编译或替换 authority。", '',
        f"完整产品 CPU {counts['tests']}项：{counts['tests']-counts['skipped']}通过、{counts['skipped']}个既有研究入口理由跳过；"
        f"无设备安装{install['installed_files_checked']}文件通过；文本、B8、8K、视觉、通信及大配置六路径启动预检通过。"
        'Native三库与sidecar/构建回执原样核对。', '',
        '先完成持久row2、外部输入gain、核心18三试点；随后49项全部另跑新进程单循环。'
        '完整链保留原两个owner、A/B/B三循环验收及本轮R7正式模式的实际logits/hidden/hit、消费者、计数、OFF/health和资源零证明。'
        'alias15只免除fault数值重复，其他门禁保留。', '',
        '大配置实测：上下文服务8192、max_num_seqs=4；18.api_half与row14_int8_token_post各发两个同时提交、宿主排队的6-token请求。'
        'list/show/inject/query/clean、未知名称及重复操作负例、故障API差异、OFF/health精确恢复、逐rank无许可和audit=0均由原件核对。'
        '这项比较API choices/token logprob，不冒称完整logits测量。', '',
        '## 取件与使用', '',
        '校验交付索引的ZIP SHA及包内manifest/SHA256SUMS，安装同包三个wheel（0.4.0rc8 / 0.3.0rc8），'
        '不得混入另一份开发源码。完整682文件身份源码、Native三库/构建回执、环境、CPU/安装记录、L3、41行台账、49项目标census、'
        '效果表、逐rank计数和用户文档随包。大型原件ZIP仅放D盘，交付索引记录路径和SHA，不新建归档仓库。', '',
        '```sh', 'python -m pip install --no-index --no-deps --no-compile --force-reinstall ./candidate/wheels/*.whl',
        'python verify_delivery.py --core-dir . --archive /data/P5-B-R7-originals.zip --restore-originals --review-chains', '```', '',
        '部署可信初始化器逐rank安装固定SHA的formal-registry，见docs/r7-formal-integration.md。'
        '正式使用registration/l3.json及registered.cfe，不装临时验收许可。'
        '新组合仍走独立验收许可；tools/bind_acceptance_frontend.py只读真实session生成未授资格的验收前端。'
        'historical-acceptance-r6保留P5-A.1两份验收文件原字节，仅供格式追溯，不能借旧SHA。', '',
        '## 边界', '',
        '- 唯一资格为Ascend910B4、已记录驱动/固件、CANN9.1、vLLM0.26、Qwen3.8 W8A8、TP2/eager及精确软件/模型/Native身份；不授予A3或V4资格。',
        '- 正式范围跟随真实服务配置，已验证工作负载仍分别记录；大范围、256token及分块prefill观察在演示之后，不是这次全部49项已测。',
        '- 该机制只验证过串行请求；开启期间宿主会把并发请求排队逐个执行。绕过宿主入口的并发请求可能触发守卫，使服务进入 C 隔离，需要重建服务。B8保留真实并发且批内至少两个decode请求才注入。',
        '- alias15是ND视图别名断开语义；原base不初始化，故障值依赖未初始化内存，不逐位可复现。真实命中/消费者、每循环效果及精确恢复仍要求。',
        '- row24只改变采样得分；模型logits和短文本可不变，NLL/PPL保留null及原因。截断回答不作准确率评分，不给E1–E4分级。效果表将历史teacher-forced指标与本轮测量分开。',
        '- 持久计数按原事务单位保留，不当作每次模型前向；changed_elements独立，changed<applied允许，eligible失败不能豁免。LM-head非词表所属rank不补写入。',
        '- A/B只覆盖已证明的失败边界：row2后置B、row14 int8 token post后置A/B；其余不能证明合法返回/同步/恢复则C。正常注入通过不等于所有错误可续跑。C对外不可用、拒绝普通请求和enable，可能引擎退出；只通过重建服务解除。',
        '- 33、34仍按D103暂缓；8/13需V4路由语义；29等后续任务不并入本包。', '',
        '黄区审视包已统一49项；黄区六条命令原文已收到，无需再补命令证据。下一步是B.1宿主模拟入口演练及负责人演示/截图；'
        '本包实测为Python兼容CLI，不声称已经测试黄区ELF。', '']
    target = DOCS / 'P5-B-one-page-summary.md'
    target.write_text('\n'.join(lines), encoding='utf8', newline='\n')
    transition_path = HERE / 'R6-R7-authorization-transition-r2.json'
    transition = load(transition_path)
    impact = dict(status='R7_REVIEWED_CHANGES_AND_ALL_49_NPU_EQUIVALENCE_COMPLETE',
        implementation_sha256=proof['implementation_sha256'], source_commit=proof['source_commit'],
        transition_sha256=sha_file(transition_path), unchanged_files=transition['unchanged_files'],
        changes=transition['changed'], native_unchanged=transition['native_unchanged'],
        actual_no_permit_cycles=49, new_process_proof='registration/l3.json release_chain per item',
        historical_transition_kept='Original transition says NPU pending at source review time; this final record closes it',
        admission='Reviewed formal identity replaces temporary acceptance permit only in PRODUCT_REGISTERED',
        policies='Service range follows actual deployment; ordinary host requests queue; Batch remains concurrent',
        safety='Ownership, device drain, KV page generation and exact restore guards retained',
        inference='All 49 joined to historical fingerprints; alias15 only fault-value repeat exemption; no transform changed')
    (DOCS / 'P5-B-impact-review.json').write_text(json.dumps(impact, ensure_ascii=False, indent=2) + '\n', encoding='utf8', newline='\n')
    return dict(path=str(target), sha256=sha_file(target), counts=status['counts'])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for key in ('records', 'large', 'tag'):
        p.add_argument('--' + key, required=True)
    print(json.dumps(write(**vars(p.parse_args()))))
