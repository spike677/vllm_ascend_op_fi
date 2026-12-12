"""Freeze deployment-specific trial expectations from verified image and candidate bytes."""
import hashlib,json,collections,sys
from pathlib import Path

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def freeze(p,build,family,archives):
    v4=family=='v4'
    tag='v0.30.0-a3-fae1284bda31' if v4 else 'v0.32.0rc1-a3-ceeb43a7cc17'
    proof=json.loads((p/(tag+'-s0-r1-pc.json')).read_bytes())
    mp=archives/tag/'s0-r1/output/capture/manifest.json'
    assert sha(mp)==proof['manifest_sha256'] and proof['status']=='PC_SHA_VERIFIED'
    m=json.loads(mp.read_bytes())
    src='vllm_ascend/models/deepseek_'+family+'/model.py'
    runner='vllm_ascend/worker/'+('model_runner_v1.py' if v4 else 'v1/model_runner.py')
    ids={k:m['files'][k]['sha256'] for k in (src,runner,'vllm/distributed/parallel_state.py','vllm_ascend/ops/vocab_parallel_embedding.py')}
    facts=json.loads((p/'holdout-qwen2-026-v4.json').read_bytes())
    files=json.loads((build/'source-manifest.json').read_bytes())
    model='DeepSeek-V4-Flash-0731-w8a8' if v4 else 'DeepSeek-V4.1-Flash-1017-w4a8'
    picks={'generic.logits.random':'V1 compute_logits 产生已聚合词表，核对实际标准分片、采样器读取、每个 rank 的调用次数。',
           'b3.row38.communication_quant.entry':'只包装实际 TP 组 all_reduce 入口。直接调用 torch.ops 的通路不算命中。核对八 rank BF16 布局与实际调用。'} if v4 else {}
    why={
        'attention.full_attention_backend':'稀疏或滑窗后端，常规全注意力实现不能证明真实消费。',
        'attention.new_key_all_layers':'缺少压缩 KV、索引和实际页归属的联合恢复证据。',
        'attention.output_projection':'输出投影切片、量化及归并边界待审。',
        'attention.rope':'需要核对压缩位置和旋转分支，不复用普通 RoPE 父模块。',
        'decoder.dynamic_quant_projection':'需要逐投影验证动态尺度、共享输入与 DQ/QMM 消费者。',
        'decoder.final_mlp_output_projection.last_valid_token':'共享专家与路由专家的最后有效行不能直接对应。',
        'decoder.generic_activation':'需要验证全部 Norm、MLP、attention 输出。融合会跳过模块调用。',
        'decoder.input_and_post_attention_norm':'post-attention 可能经 npu_rms_norm_cast 直接读权重，不能保证两处模块命中。',
        'decoder.lm_head':'未核对权重写入、分片及原位恢复。',
        'decoder.local_column_projection':'本地列切分与实际读边界未核对。',
        'decoder.logits':'本批仅验证有限扰动，未审核非有限值的采样和返回路径。',
        'decoder.mlp_output':'mHC 合并消费与专家输出分片未证实。',
        'decoder.native_residual_projection':'未核对 Native 调用和共享输入的实际生命周期。',
        'decoder.swiglu_output':'专家融合激活无法假定为独立 SwiGLU 输出。',
        'sampler.exponential_noise':'尚未绑定该镜像实际采样噪声读取路径。',
        'tp.collective_buffers':'Native 路径需核对具体 HCCL ABI、预加载和真实完成证据。',
        'vision.patch_conv3d':'此部署未配置视觉请求或视觉塔。'}
    rows=[]
    for old in facts['rows']:
        r={k:old[k] for k in ('internal_name','public_name','role','fidelity')}
        name=r['internal_name']
        reason=picks.get(name,why[r['role']])
        if not v4:
            reason='尚无该部署的产品绑定，待裸服务确认。'+reason
            if r['role']=='tp.collective_buffers':reason='待裸服务、实际 TP/EP 组与 V4.1 分支核对。'
            if r['role']=='decoder.logits':reason='V4.1 的模型头与计算路径需单独绑定，待裸服务确认。'
            if r['role']=='decoder.input_and_post_attention_norm':reason='需核对 V4.1 的 mHC、CED 和融合归一化的真实边界。'
            if r['role'].startswith('attention.'):reason+=' 另核对 CSA2 与 FP4 主 KV。'
            if r['role'] in ('decoder.mlp_output','decoder.dynamic_quant_projection','decoder.swiglu_output'):
                reason+=' 另核对 W4A8 专家布局。'
        rows.append(dict(r,state='EXPECTED_OPEN' if name in picks else 'EXPECTED_CLOSED',reason=reason))
    assert len(rows)==len(set(x['internal_name'] for x in rows))==67 and len(set(x['public_name'] for x in rows))==65
    assert {x['internal_name'] for x in rows if x['state']=='EXPECTED_OPEN'}==set(picks)
    result=dict(schema='dcat.a3.candidate_forecast.v1',model=model,config_sha256=None,
        scope='Current candidate product admission, no physical A3 observation. Actual artifact/config binding pending.',
        image=m['image_id'],digest=m['repo_digest'],manifest_sha256=sha(mp),source_facts=ids,
        deployment=dict(tp=8,dp=1,ep=8,runner='V1',eager=True,async_scheduling=False,prefix_cache=False,
                        speculative=False,context=4096 if v4 else 32768,max_num_seqs=1 if v4 else 16),
        script_sha256=sha(p/'yellow-a3'/('start-'+family+'.sh')),catalogue=files['fault_injection/b3/catalogue.py'],
        implementation=sha(build/'source-manifest.json'),source_rules=files['fault_injection/b3/official_v4.py'],
        evidence_class='STATIC_ONLY',qualification_granted=False,counts=collections.Counter(r['state'] for r in rows),rows=rows)
    path=p/('official-'+family+'-forecast-r1.json')
    with path.open('xb') as f:f.write((json.dumps(result,ensure_ascii=False,indent=2)+'\n').encode())
    print(path.name,sha(path),result['counts'])

if __name__=='__main__':
    for family in ('v4','v41'):freeze(Path(sys.argv[1]),Path(sys.argv[2]),family,Path(sys.argv[3]))
