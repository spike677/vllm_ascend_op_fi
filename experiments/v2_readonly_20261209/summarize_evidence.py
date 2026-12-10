"""Generate factual V2 census indexes; never changes a binding or qualification."""
from pathlib import Path
import collections
import hashlib
import json
import re


ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / 'docs/v1.1-20261206/entry-audit-20261207'
DATA = ROOT / '.codex-tmp/v2-20261209'


def read(p):
    return json.loads(p.read_bytes())


def write(p, value):
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf8')


def census_index(kind, window):
    base = DATA / window
    survey = read(base / 'survey-before.json')
    events = {0: [], 1: []}
    for page in sorted(base.glob('capture-page-*.json')):
        for rank in read(page)['ranks']:
            events[rank['rank']].extend(rank['events'])
    rows = []
    for rank in survey['ranks']:
        ev = events[rank['rank']]
        for module in rank['model_capabilities']['modules']:
            quant = module['quantization']
            if not quant:
                continue
            path = module['path']
            exact = [e for e in ev if e['kind'] == 'operator' and path in e.get('module_stack', [])]
            parent = path.rsplit('.', 1)[0]
            enclosing = [e for e in ev if e['kind'] == 'operator' and parent in e.get('module_stack', [])]
            rows.append(dict(rank=rank['rank'], module=path,
                layer=int(re.search(r'\.layers\.(\d+)\.', path).group(1)) if re.search(r'\.layers\.(\d+)\.', path) else None,
                quantization_method=quant['scheme'], method_source_sha256=quant['apply'].get('source_sha256'),
                exact_module_operator_counts=dict(collections.Counter(e['name'] for e in exact)),
                enclosing_scope_operator_counts=dict(collections.Counter(e['name'] for e in enclosing)),
                exact_event_sequences=[e['sequence'] for e in exact],
                consumer_proof='NOT_ESTABLISHED_BY_SCOPE_MEMBERSHIP',
                interpretation='Exact stack membership is observed scope, not proof of an internal tensor consumer. Enclosing events may belong to sibling modules.'))
    result = dict(model=kind, window=window, source='survey-before.json + capture-page-*.json',
        survey_sha256=hashlib.sha256((base/'survey-before.json').read_bytes()).hexdigest(), rows=rows,
        qualification_granted=False)
    write(DOC / ('v2-' + kind + '-quantization-event-index.json'), result)
    return survey


def main():
    census_index('qwen38', 'qwen38-w05')
    q4 = census_index('qwen4', 'qwen4-w01')
    names = q4['ranks'][0]['deployment']['public_names']
    inventory = read(DOC/'p1-capability-families-65.json')['rows']
    policies = {
        'generic_module_output': ('改代码', '复用数值原语；新增角色与 V2 绑定。gated residual 的 mix/combine 不是原 RMSNorm forward；MoE 内部 SwiGLU 浮点结果尚未观测。'),
        'generic_output': ('改代码', '复用输出端原语；补 V2 logits→sampling 行关联与实际词表分片。temperature=0 未验证随机采样分支。'),
        'tp_collective_entry': ('改代码', '已见 vllm::all_reduce，TP 实际成员 [0,1]；并行组源码漂移仍待语义审查，不能仅凭组存在放行。'),
        'w8a8_quantization': ('改代码', '20 个 W8A8 模块可见，但 QSA shared_dynamic_quant 内部 DQ→QMM 消费尚无完整观测；PreparedLinearInput 和角色需单独审查。'),
        'int8_weight_and_w8a8_scale': ('不可用', '当前角色要求的 attention o_proj 为非量化路径；40 个 W4A8 专家不能当作 INT8 o_proj。换角色或 packed 权重支持须另批。'),
        'kv_attention_rope': ('KV 后端适配', '框架已有 QSA raw/compressed/index cache 读写；注入工具需适配 owner、布局、写入时点、真实消费及释放围栏。GDN 递推状态不是分页 K/V。现有模块边界不能证明内部缓存恢复。'),
        'vision': ('未走到', '本窗口 language-model-only，没有视觉 Conv3d；不能据此断言整个模型不支持视觉。'),
        'native': ('不可用', '本轮不适配 Native。Qwen4 hidden_size=2048，与原 residual 5120 布局不同；实际 QSA/GDN 也不能替代已审 FIA/Native 路径。'),
    }
    blocked = {'attention.alias_write_loss','kv.misdirect.in_block','kv.misdirect.cross_block'}
    rows=[]
    for item in inventory:
        name=item['public_name'];action,why=policies[item['capability_family']]
        if name in blocked: action,why='不可用','保留历史阻塞；本次只读证据不解除阻塞。'
        if name=='attention.denominator_proxy':action,why='attention 后端适配','第 28 行 denominator 现象代理；需定位 QSA 实际 attention 结果、时点和消费，不能沿用 FIA 入口或冒充内部 denominator 机理注入。'
        if name.startswith('rope.position_'):action,why='RoPE 入口适配','框架已有位置与旋转计算；注入工具需定位 QSA 的实际 RoPE 入口，核对有效 token 行、position 与 cos/sin 的关系、融合分支和真实消费；不是 KV 缓存写入适配。'
        if name=='quant.batch_scale_crowding':why+=' 本轮 max-num-seqs=1，多请求同批行归属未走到。'
        rows.append(dict(public_name=name,internal_names=item['internal_names'],family=item['capability_family'],
            fixed_layer=item['fixed_layer'],contracts=item['contracts'],role_ids=item['role_ids'],
            runtime_state=names[name]['state'],runtime_reason=names[name]['reason'],
            assessment=action,reason=why,enabled=False,
            shared_prerequisite='C23/C36/C37/C38 未证明；V2 只读不构成资格',
            evidence=['qwen4-w01/survey-before.json','qwen4-w01/capture-page-*.json','v2-qwen4-quantization-event-index.json']))
    assert len(rows)==65 and len({r['public_name'] for r in rows})==65
    groups=collections.defaultdict(collections.Counter)
    for row in rows:
        for layer in row['fixed_layer']: groups[layer][row['assessment']]+=1
    result=dict(status='READONLY_MANUAL_GAP_ASSESSMENT_NOT_QUALIFICATION',assessment_revised='2026-12-10',runtime_observed='2026-12-09 qwen4-w01',rows=rows,
        assessment_counts=dict(collections.Counter(r['assessment'] for r in rows)),
        runtime_counts=q4['ranks'][0]['deployment']['name_states'],
        by_fixed_layer={k:dict(v) for k,v in sorted(groups.items())},
        group_note='A name may use several fixed layers; fixed-layer totals are not distinct-name totals.',
        current_enabled=0,qualification_granted=False)
    write(DOC/'v2-qwen4-gap-65.json',result)
    lines=['# Qwen4：65 个名字只读缺口表','',
        '适配分类于 2026-12-10 修订；运行时数字仍来自 12-09 qwen4-w01 原件：7 项 unavailable、58 项 unknown、0 项可开启，不代表此后新候选实测。该原件中 C23/C36/C37/C38 均未证明。',
        '','“改代码”仅指需要补语义角色/契约/绑定，不授权现在修改。位置索引来自原件，嵌套作用域关系不等于消费证明。',
        '','## 按 fixed_layer 统计','',
        '| fixed_layer | 分类计数（同名可跨层） |','|---|---|']
    lines += ['| '+k+' | '+', '.join(f'{a} {n}' for a,n in v.items())+' |' for k,v in sorted(groups.items())]
    lines += ['','## 逐项','', '| 名字 | 机制族 | fixed_layer | 运行时 | 后续工作 | 原因 |','|---|---|---|---|---|---|']
    lines += ['| '+' | '.join([r['public_name'],r['family'],','.join(r['fixed_layer']),r['runtime_state'],r['assessment'],r['reason']])+' |' for r in rows]
    (DOC/'v2-qwen4-gap-65.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(result['assessment_counts'])


if __name__=='__main__':
    main()
