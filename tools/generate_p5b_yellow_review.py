"""Generate the 49-name P5-B syntax handoff from actual final registration."""
import argparse
import configparser
import json
import shutil
from pathlib import Path

from dcatpfi_tools.records import load, sha_file, verify_l3


def generate(registration, output):
    registration, output = Path(registration), Path(output)
    if output.exists():
        raise ValueError('NEW_P5_B_YELLOW_REVIEW_DIRECTORY_REQUIRED')
    records = load(registration / 'l3.json')['records']; verify_l3(records)
    if len(records) != 49 or any(r.get('implementation_status') != 'FORMAL_PASS'
            or r.get('mode') != 'PRODUCT_REGISTERED'
            or r.get('formal_execution', {}).get('status') != 'OBSERVED_ALL_RANK_NO_PERMIT' for r in records):
        raise ValueError('P5_B_49_VERIFIED_FORMAL_RECORDS_REQUIRED')
    authority_sha = sha_file(registration / 'formal-registry.json')
    if any(r.get('authority_registry_sha256') != authority_sha for r in records):
        raise ValueError('P5_B_TESTED_AUTHORITY_REQUIRED')
    config = configparser.ConfigParser(interpolation=None); config.optionxform = str
    config.read(registration / 'registered.cfe', encoding='utf-8-sig')
    sections = {v['mechanism']: k.strip() for k, v in config.items()
                if k != 'DEFAULT' and v.get('row_only') != 'true'}
    if set(sections) != {r['mechanism'] for r in records}:
        raise ValueError('P5_B_CFE_EXACT_NAME_SET_REQUIRED')
    lines = ['# P5-B：49 项正式路径命令审视', '',
        '本包按旧版 CFE 接入。黄区使用自己的 patched 旧版 dcat ELF 确认命令格式、CFE、提示和返回码。'
        '蓝区已验证的是包内精确 A2 / vLLM 0.26 / Qwen3.8 W8A8 / TP2 组合；'
        '不能把 A3 或 V4 当成已登记，不能改硬件/模型字段借用登记。', '',
        '## 取件和接入', '',
        '1. 先校验最终 P5-B 交付索引、ZIP 和 manifest，再安装同包三个 wheel；不混入另一份源码目录。',
        '2. 可信部署初始化器按主包 r7-formal-integration.md 安装固定 SHA 的 formal-registry.json。'
        '宿主保留鉴权；CLI 不创建信任、不能安装验收许可或登记。',
        '3. 设置 `DCAT_L3=/可信目录/l3.json`、`DCAT_SOCKET=/可信会话/session.sock`，'
        '使用 merge_cfe.py 将 registered.cfe 追加到旧版 dcat 二进制同目录的 cfe.cnf；先 --check，再生成新文件，不覆盖旧配置。',
        '4. 正式组合使用 PRODUCT_REGISTERED，不安装临时验收许可；身份不匹配应被拒绝。'
        '黄区的实际语法确认和负责人演示仍单独等待，不把这份格式审视当成 A3 验收。', '',
        '旧版基线 V100R001C20（.87）SHA256：669d6dd83e00440c9d7b09bf663215d9c7666cbddd9c7fa48aa48369d946be73；'
        '不使用 .86 新版开源 dcat 作格式判据。首次接入建议使用 0.26 容器，0.30 后续适配。', '',
        'Python >=3.10 的独立环境和 PATH 包装脚本、cfed.cpp 待补项目见 legacy-cfe-integration.md。'
        '黄区负责字段替换、可选变量删除、额外参数拒绝、101→4 及 system 退出码映射。', '',
        '同一真实服务执行：`dcat "list fault"` → `dcat "show <机制>"` → 基线推理 → `dcat "inject <机制>"` → '
        '故障推理 → `dcat "query <机制>"` → `dcat "clean <机制>"` → OFF/health 和 audit。', '',
        '普通请求经过可信宿主 request() 排队；B8 保留真实并发。不得绕过宿主访问私有后端。', '',
        '该机制只验证过串行请求；开启期间宿主会把并发请求排队逐个执行。'
        '绕过宿主入口的并发请求可能触发守卫，使服务进入 C 隔离，需要重建服务。', '',
        '退出码：0 成功；2 参数/歧义；4 契约拒绝（保留拒绝码）；5 工具或服务异常。'
        '未知名称、重复 inject、重复 clean、未登记或身份漂移必须按实际返回记录。', '',
        '## 逐项精确名称', '']
    for index, record in enumerate(records, 1):
        name = record['mechanism']
        if sections[name] != 'm' + name.encode().hex():
            raise ValueError('P5_B_SECTION_NAME_MISMATCH')
        chain_ref = record['release_chain']; chain_path = registration / chain_ref['path']
        if sha_file(chain_path) != chain_ref['sha256']:
            raise ValueError('P5_B_CHAIN_SHA_MISMATCH')
        env_ref = load(chain_path)['final_environment']; env_path = registration / env_ref['path']
        if sha_file(env_path) != env_ref['sha256']:
            raise ValueError('P5_B_ENVIRONMENT_SHA_MISMATCH')
        env = load(env_path)
        lines += [f'### {index}. `{name}`', '',
            f"profile：`{env['profile']}`；class：`{record['class_id']}`。",
            '已验证范围：`' + json.dumps(record['validated_range'], ensure_ascii=False) + '`。'
            '正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。', '',
            '```sh', *['dcat "'+verb+' '+name+'"' for verb in ('show','inject','query','clean')], '```', '']
    lines += ['## 特殊要求', '',
        '- 15.alias_detach 已恢复为本轮 49 项之一；只免除 fault logits/hidden 可重复要求，命中指纹、消费者、每循环效果及 OFF/health 精确恢复仍保留。',
        '- Batch 只在至少两个真实请求同处一个 decode 批次时触发；B1 跳过，恢复金丝雀必须串行。',
        '- 视觉九项使用真实图片；已验证工作负载是确定性 64×64 图片，不能用纯文本补造视觉调用。',
        '- 第38行两个通信变体已验证16 token；第6行需8K部署且实际位置达到4096。',
        '- 持久权重和KV必须保留租约、页面归属、代际、排空与恢复检查；C状态拒绝正常推理和新的开启，需重建服务。',
        '- row24 改变采样得分，不能据此声称模型 logits 或短文本必然变化。',
        '- 33、34仍暂缓，不导出为本轮可执行正式能力。', '']
    output.mkdir(parents=True)
    for name in ('l3.json', 'registered.cfe'):
        shutil.copyfile(registration / name, output / name)
    repo=Path(__file__).resolve().parents[1]
    for source in ('tools/merge_cfe.py','tools/legacy_dcat_demo.py','tools/legacy-cfe-bin/dcatpfi-registry',
                   'docs/worker_core_v1/q38_a2_full_20261201/legacy-cfe-integration.md'):
        shutil.copyfile(repo/source,output/Path(source).name)
    (output / 'commands-49.md').write_text('\n'.join(lines), encoding='utf8', newline='\n')
    proof = dict(status='P5_B_49_NAME_SYNTAX_REVIEW_ONLY', records=49,
        authority_registry_sha256=authority_sha, a3_qualification_granted=False,
        awaiting='YELLOW_ELF_SYNTAX_CONFIRMATION_BEFORE_DEMONSTRATION',
        files={p.name: sha_file(p) for p in output.iterdir() if p.is_file()},
        generator_sha256=sha_file(__file__))
    (output / 'review-manifest.json').write_text(json.dumps(proof, ensure_ascii=False, indent=2) + '\n', encoding='utf8', newline='\n')
    return proof


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--registration', required=True); p.add_argument('--output', required=True)
    print(json.dumps(generate(**vars(p.parse_args()))))
