"""Publish observed targets separately from candidate rules and qualification.

Only named evidence files/sidecars are read. Missing evidence stays explicit;
model layer names are never synthesized from a layer count.
"""
import argparse, hashlib, json
from pathlib import Path


def rule(name):
    native=False
    if name.startswith('external.row2') and name not in ('external.row24_exponential_noise',):
        if name.startswith('external.row21'):
            return ('量化投影持久weight_scale','W8A8量化投影；实际scale对象、派生副本和QMM消费者；独占租约',False)
        if name.startswith(('external.row2_faulty','external.row2_param')):
            return ('量化投影int8权重主体','W8A8的实际NZ权重存储；ACL公开接口只读字节见证，无需另编动态库；不把scale当权重主体',False)
    if name.startswith('external.row12'):return ('lm_head词表权重行','实际ParallelLMHead及各rank词表区间；目标token10/11/12；非持有rank守卫',False)
    if name.startswith(('external.row14','external.row40')):return ('full-attention的真实K/V cache','attention impl实际cache、slot_mapping和页/列布局；prefill/decode请求归属；实际FIA读取',False)
    if name.startswith('external.row6'):return ('RoPE实际position输入','8K已审查部署；位置跨4096；实际旋转输入；不是调度索引冒充激活',False)
    if name.startswith('external.row38'):return ('TP通信入口' if 'entry' in name else '原生HCCL归约边界','TP运行组、两个rank、同次真实collective；缺rank拒绝；原缓冲区精确恢复','hccl' in name)
    if name.startswith('external.row24'):return ('采样器指数噪声除法','正temperature、真实概率与噪声张量对应；aten.div_消费者；贪心负例',False)
    if name.startswith('3.'):return ('融合SwiGLU输出','实际SiluAndMul且路径以.mlp.act_fn结尾；BF16连续token矩阵；DynamicQuant→QMM关联',False)
    if name.startswith(('10.','11.','external.quant_result','external.row37')):
        return ('W8A8投影DynamicQuant/QMM输入','实际LinearBase与固定量化scheme源码SHA；真实Q、pertoken_scale和QMM对象关联；逐请求有效行',False)
    if name.startswith('quant.'):return ('同decode批次DynamicQuant共享scale','实际至少2请求；原QMM消费Q/scale；真实调度行映射；B8部署',False)
    if name.startswith('external.module_input'):return ('投影模块输入','BF16真实输入缓冲；原DynamicQuant消费者；非目标行和字节恢复',False)
    if name.startswith('external.mlp_output'):return ('MLP输出行','具有gate_up_proj/act_fn/down_proj的真实模块；下游add消费；请求行对应',False)
    if name.startswith('external.row19'):return ('非量化词表投影','实际ParallelLMHead、未量化embedding method；BF16矩阵与完整K范围控制',False)
    if name.startswith(('external.conv3d','32.','17.','20.operator')):
        return ('视觉真实Conv3d输入/输出','有真实图片请求及视觉塔；实际Conv3d形状、stride/padding/dilation/groups；非视觉请求不造调用',False)
    if name.startswith('15.'):return ('Attention预分配output视图','impl真实写入output→o_proj消费者；ND别名断开；不声称私有格式触发',False)
    if name.startswith('18.'):return ('真实RMSNorm返回','实际norm/fused norm输出；BF16张量、真实下游消费者；命名变体分别统计',False)
    if name.startswith('22.'):return ('融合mRoPE的Q/K行','full-attention与融合旋转实际调用；三维position/partial/interleaved按部署绑定',False)
    if name.startswith('28.'):return ('full-attention query分区','真实Q/K/V、序列和mask；请求行分区效果代理；不声称原kernel历史复刻',False)
    if name.startswith('31.'):return ('量化投影scale或反量化重算边界','实际W8A8量化方案、Q/scale/QMM；源代码身份固定；全rank连续调用',False)
    if name=='39.matmul_range':return ('投影累加输出','真实量化/非量化线性调用；完整控制参考、BF16消费者和范围错误变体',False)
    if name=='39.output_proxy':return ('投影BF16 ND输出','真实BF16 ND输出及消费者；TorchDispatchMode；新增Inf与上游已有Inf分开；非有限logits结构化取证',False)
    if name=='20.buffer_substitute':return ('DynamicQuant真实输入缓冲','已审查Native库；真实活跃decoder residual作源，覆盖输入末行64元素；原DynamicQuant/QMM消费后恢复；不是executor指针替换',True)
    if name=='26.fia_destination':return ('FIA真实residual目的缓冲','实际FIA输出→当前residual存储；同stream读取及安全恢复；不声称kernel越界',True)
    if name=='41.tail_column':return ('真实KV写入区域','ScatterPaKvCache实际布局、尾列与消费者FIA；Native对象范围和恢复边界',True)
    raise ValueError('RULE_UNDECLARED:'+name)


SIDECARS={
 'quant-saturation':'external.quant_result_saturation','quant-rounding_trunc':'external.row37_rounding_trunc',
 'approved-act_fn_output_mantissa3_round':'3.act_fn_output_mantissa3_round',
 'approved-act_fn_output_fp16_round':'3.act_fn_output_fp16_round','approved-qmm_pertoken_scale_gain':'10.qmm_pertoken_scale_gain',
 'approved-faulty_requant_half':'11.faulty_requant_half','vision-input_e4m3range':'32.conv3d_input_e4m3range_fakequant',
 'vision-compute_fp16':'external.conv3d_compute_downcast','vision-output_gain':'external.conv3d_output_gain',
 'module-input_gain':'external.module_input_gain','module-mlp_rows':'external.mlp_output_rows',
 'reverse-splitk4_bf16':'external.row19_bf16_reverse_splitk','sampler-odd_noise_x2':'external.row24_exponential_noise'}


def targets(value):
    names=set();consumers=set()
    def walk(v):
        if isinstance(v,dict):
            for k,x in v.items():
                if k in ('site','module_path','target_path','projection') and isinstance(x,str) and x:names.add(x)
                if k=='consumer_operator' and isinstance(x,str) and x:consumers.add(x)
                if k=='sites' and isinstance(x,list):names.update(n for n in x if isinstance(n,str) and n)
                if k not in ('hidden','logits','probability_changes'):walk(x)
        elif isinstance(v,list):
            for x in v:walk(x)
    walk(value)
    return sorted(names),sorted(consumers)


def build(repo,evidence):
    meta=json.loads((repo/'dcatpfi_tools/metadata.json').read_bytes())['mechanisms']
    out={m['mechanism']:dict(mechanism=m['mechanism'],semantic_role=rule(m['mechanism'])[0],
        selection_rule=rule(m['mechanism'])[1],native_dependency=rule(m['mechanism'])[2],
        coverage=m['coverage'],actual_targets=[],consumer_operators=[],evidence=[],qualification_granted=False) for m in meta}
    def add(name,path,data):
        if name not in out:return
        ts,cs=targets(data)
        if not ts:return
        row=out[name];row['actual_targets']=sorted(set(row['actual_targets'])|set(ts))
        row['consumer_operators']=sorted(set(row['consumer_operators'])|set(cs))
        row['evidence'].append(dict(path=path.relative_to(repo).as_posix(),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),scope='DEVELOPMENT_OBSERVATION_NOT_FINAL_QUALIFICATION'))
    for p in sorted(evidence.rglob('*.jsonl')):
        stem=p.stem.rsplit('-rank',1)[0];name=SIDECARS.get(stem)
        if stem=='vision-compute_fp16' and 'visual-more' in str(p):name='external.conv3d_internal_recompute'
        if stem.startswith('vision-20.'):name=stem[len('vision-'):]
        if not name:continue
        for line in p.read_text().splitlines():add(name,p,json.loads(line))
    for p in sorted(evidence.rglob('product_http_*.json')):
        d=json.loads(p.read_bytes());add(d.get('mechanism'),p,d)
    for row in out.values():
        row['actual_target_status']='OBSERVED_DEVELOPMENT_ONLY' if row['actual_targets'] else 'ACTUAL_TARGET_EVIDENCE_NOT_YET_INDEXED'
        row['evidence']=list({(x['path'],x['sha256']):x for x in row['evidence']}.values())
    return dict(schema='dcat.auto_target_census.v1',combination='BLUE_A2_QWEN38_026_TP2',
        limitations=['自动选点只提出候选，不授予资格','源码SHA变化必须重审','融合内部角色不可见时报告不可用，不能猜测','其它模型未验收；缺少原件的目标不合成'],entries=list(out.values()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=build(a.repo,a.repo/'experiments/q38_a2_full_20261201/evidence')
    with a.output.open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps(dict(entries=len(result['entries']),observed=sum(bool(r['actual_targets']) for r in result['entries']),qualification_granted=False)))
