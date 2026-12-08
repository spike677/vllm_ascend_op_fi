"""Document reviewed capability families; never alter product admission or evidence."""
import collections
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DOCS=ROOT/'docs/v1.1-20261206/entry-audit-20261207'
SOURCE=ROOT/'.codex-tmp/contracts-candidates/ca63/extracted/source'
NATIVE={'attention.destination_misdirect','projection.input_buffer_swap','kv.tail_corruption','comm.allreduce_quant.native'}
EXPECTED={'generic_module_output':13,'generic_output':6,'tp_collective_entry':1,
          'w8a8_quantization':9,'int8_weight_and_w8a8_scale':7,
          'kv_attention_rope':20,'native':4,'vision':5}

def annotation(row):
    name=row['public_name'];contracts=set(row['contracts'])
    if name in NATIVE:
        family='native';assert contracts & {'C25','C26'}
        facts={
          'attention.destination_misdirect':'同层同一步真实 FIA 输出 3072 列、BF16 residual 5120 列、实际有效 token 行；真实 norm 消费与 Native 恢复。3072/5120 是模型维度与故障数学前提，不是硬件限制。',
          'projection.input_buffer_swap':'W8A8 DQ 的真实输入、同层 residual 与本地输入整行宽度相等、Native 读写租约及真实消费者。宽度属于模型/数学前提，不是硬件限制；本项不能直接套用第26行的两列宽常量。',
          'kv.tail_corruption':'已审注意力 KV 页面布局、真实写入与 attention 读取、Native 区域生命周期和恢复。',
          'comm.allreduce_quant.native':'已审 HCCL/ACL ABI、真实 TP 组、数据类型/布局和 Native collective 调用；EP 组不能代替 TP 组。'}
        reason=facts[name];refs=['native.py','row26.py','native_collective_contracts.py','communication.py','model_roles.py']
    elif name.startswith('vision.'):
        family='vision';assert contracts & {'C01','C10'}
        reason='真实视觉塔 patch Conv3d、forward/forward_oot 对象、卷积参数与真实图像前向；output_gain 使用 C01，其余按各自 C10 路径核对。'
        refs=['vision.py','model_roles.py']
    elif name.startswith('weight.'):
        family='int8_weight_and_w8a8_scale';assert contracts & {'C32','C33'}
        reason=('W8A8 o_proj 的 BF16 weight_scale 和 FP32 派生 scale 同步改写及恢复；不是 BF16 通用权重故障。'
                if name=='weight.scale_corruption' else '已审全注意力 o_proj 的 INT8 物理权重、布局、真实读取和 ACL 字节恢复；不支持 BF16 通用权重或 INT4 packed 替代。')
        refs=['weights.py','parameter_contracts.py','model_roles.py']
    elif name=='comm.allreduce_quant.entry':
        family='tp_collective_entry';assert 'C24' in contracts
        reason='真实 TP 通信入口和 N-rank 成员、实际规约张量与消费；EP 路由需另审，不能按名字推断等价。'
        refs=['communication.py','collective_contracts.py','model_roles.py']
    elif name.startswith(('quant.','matmul.')) or name=='projection.input_attenuation':
        family='w8a8_quantization';assert 'C04' in contracts
        reason='已审 AscendW8A8DynamicLinearMethod、INT8 DQ→QMM 配对和实际输入/scale；角色限制仍保留，W4A8 专家不能冒充 W8A8。'
        if name=='quant.batch_scale_crowding':reason+=' 另需同一批次的真实多请求行映射。'
        if name=='matmul.accumulation_range':reason+=' 角色为 R12 本地 ColumnParallelLinear，不与 R02 投影后缀范围混同；第39行本轮仅标注，不开发或回归。'
        refs=['model_roles.py','quant_contracts.py','quant.py']
    elif name.startswith(('logits.','lm_head.','sampling.')):
        family='generic_output';assert contracts & {'C08','C09','C22','C33'}
        reason=('非共享浮点 LM-head、实际词表分片及本 rank 目标行，零写入须有非归属证明。' if name=='lm_head.vocabulary_collapse'
                else '真实 LM-head/logits/采样入口及消费者，词表/有效行和执行帧可对应。')
        reason+=' MTP 是否启用是部署事实；多 token 校验/拒绝采样必须单独审查，不能仅凭 compute_logits 方法存在放行。'
        refs=['weights.py','logits_contracts.py','sampling.py','model_roles.py']
    elif name.startswith(('kv.','attention.','rope.')):
        family='kv_attention_rope';assert contracts & set('C%02d'%n for n in range(11,22))
        reason='已审 attention/FIA/PA 或 fused MRoPE 的实际路径、有效行及消费者；KV 另需写入槽位、页面归属和释放前恢复。QSA cache/稀疏读取不自动复用。'
        refs=['kv_slot_contract.py','kv_backend_contracts.py','kv_release_contracts.py','rope.py','attention.py','model_roles.py']
    else:
        family='generic_module_output';assert {'C01','C02'} <= contracts
        reason='真实语义模块的返回结构、shape/dtype、有效行和数值消费者，保留模块层执行边界。'
        if name=='activation.swiglu_precision':reason+=' MoE 专家的实际激活边界须可识别；融合专家不能按普通 act_fn 假设。'
        if name=='projection.nonfinite':reason+=' 当前角色是最后一层 MLP down_proj，不是任意专家投影。'
        if name.startswith('norm.') or name.startswith('activation.') and name!='activation.swiglu_precision':reason+=' 现有选点依赖 input_layernorm/post_attention_layernorm；Qwen4 gated residual 需审查边界及语义。'
        if name=='mlp.contribution_loss':reason+=' MoE 的模块返回及后续消费须现场审查；不默认将所有专家逐一注入。'
        refs=['model_roles.py','module_contracts.py','runtime.py']
    return dict(capability_family=family,model_prerequisites=reason,source_files=refs)

def main():
    path=DOCS/'a2-65-progress.json';ledger=json.loads(path.read_bytes())
    manifest_path=SOURCE.parent/'source-manifest.json'
    assert hashlib.sha256(manifest_path.read_bytes()).hexdigest()=='5cd5c745dd10f07cc69c18902b2aa49de384596da6d930280a52490cfc2d362c'
    manifest=json.loads(manifest_path.read_bytes())
    catalog=json.loads((DOCS/'entry-contract-catalog.json').read_bytes())
    contracts={c['id']:c for c in catalog['contracts']}
    recipes=collections.defaultdict(list)
    for r in catalog['recipes']:recipes[r['public_name']].append(r)
    rows=[]
    for row in ledger['rows']:
        a=annotation(row)
        source=[]
        for filename in a.pop('source_files'):
            p=SOURCE/'fault_injection/b3'/filename
            assert p.is_file(), filename
            relative='fault_injection/b3/'+filename
            actual=hashlib.sha256(p.read_bytes()).hexdigest()
            assert manifest[relative]==actual, relative
            source.append(dict(path=relative,sha256=actual))
        assert source
        fixed=sorted({contracts[c]['fixed_layer'] for r in recipes[row['public_name']] for c in r['fixed_execution_contract_ids']})
        row.update(a,capability_annotation_source=source)
        related=recipes[row['public_name']]
        required=sorted({c for r in related for c in r['required_contract_ids']})
        assert set(required)<=set(row['contracts']), row['public_name']
        rows.append(dict(public_name=row['public_name'],contracts=row['contracts'],fixed_layer=fixed,
            internal_names=[r['internal_name'] for r in related],
            role_ids=sorted({role for r in related for role in r['role_ids']}),
            branch_contracts=[b for r in related for b in r['branch_contracts']],
            **a,source_evidence=source))
    counts=dict(collections.Counter(r['capability_family'] for r in rows));assert counts==EXPECTED,counts
    assert len(rows)==65 and len({r['public_name'] for r in rows})==65
    ledger['capability_family_metadata']=dict(counts=counts,scope='DOCUMENTATION_ONLY_NOT_ADMISSION',source_candidate='ca63')
    path.write_text(json.dumps(ledger,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    report=dict(schema='dcat.p1.capability-families.v1',status='SOURCE_REVIEWED_NOT_QWEN4_QUALIFICATION',counts=counts,rows=rows,
        notes=['GDN 在 Qwen3.8 已存在，C03 是既有不透明消费者契约。',
               '六项 weight 写 INT8 物理权重；weight.scale_corruption 写 W8A8 的 BF16/FP32 scale；均不是 BF16 通用权重能力。',
               '65名分类包含本轮不处理的3个阻塞名和第39行，不构成开发授权。',
               '通用族20名是实现分类，不是Qwen4可用数；共同底座C23/C36/C37/C38仍须证明。'])
    (DOCS/'p1-capability-families-65.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    lines=['# 65 个公开名：能力族与模型前提','',*['- '+n for n in report['notes']],'',
        '|公开名|capability_family|契约（含底座） / 角色|fixed_layer|模型前提|','|---|---|---|---|---|']
    lines += ['|'+r['public_name']+'|'+r['capability_family']+'|'+', '.join(r['contracts'])+' / '+', '.join(r['role_ids'])+'|'+', '.join(r['fixed_layer'])+'|'+r['model_prerequisites']+'|' for r in sorted(rows,key=lambda r:r['public_name'])]
    (DOCS/'p1-capability-families-65.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(rows=len(rows),counts=counts)))

if __name__=='__main__':main()
