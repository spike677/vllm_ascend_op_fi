"""Pre-register independent, deployment-specific expectations before live testing."""
from independent_weekend_matrix import P,ROOT,sha,json,Counter
from generate_p3_framework_read_rules import IMAGES
from prepare_p3_static_sources import SOURCE,LOCAL

def classify(row):
    n=row['internal_name'];r=row['role']
    if r.startswith('vision.'):return False,'No patch tower in text decoder'
    if r in ('attention.output_projection','decoder.dynamic_quant_projection','decoder.local_column_projection'):
        return False,'BF16 projections lack the INT8 / dynamic W8A8 contract'
    if r=='attention.rope' or n.endswith('_pre'):
        return False,'Standalone rotary call, no reviewed fused Qwen rotary producer'
    if n=='b3.row26.attention_destination':
        return True,'Local FIA width 8 x 128 = 1024, equals residual width. Require same-step non-aliased BF16 region, AddRMSNorm reader and byte restore per rank.'
    if n=='b3.row40.kv_misdirect.cross_block':
        return True,'Dedicated 8k request spans multiple valid pages. Require live destination, consumer and clean.'
    if r=='decoder.native_residual_projection':
        return False,'No W8A8 QMM input buffer in BF16 deployment'
    if r=='attention.new_key_all_layers':return True,'Ordinary causal paged K/V, head dimension 128, post-rotation writer; check slot ownership and FIA at run time'
    if r=='attention.full_attention_backend':return True,'Attention Q/K/V to o_proj, no sliding window; verify live backend and consumer'
    if r=='tp.collective_buffers':return True,'TP2 eager RowParallelLinear reduction; check actual group'
    if r in ('decoder.logits','decoder.lm_head'):return False,'Tied input embedding and output projection. Current head protocol requires separate objects.'
    if r=='sampler.exponential_noise':return True,'0.26 V1 stochastic sampler; verify exponential branch on non-greedy request'
    if r=='decoder.input_and_post_attention_norm':return True,'Two RMSNorm sites per decoder layer; verify hidden/residual consumption'
    if r in ('decoder.generic_activation','decoder.swiglu_output','decoder.mlp_output','decoder.final_mlp_output_projection.last_valid_token'):
        return True,'Dense Qwen3MLP (Qwen2MLP alias) with SiluAndMul to down_proj and residual path; verify actual callable and reader'
    raise ValueError(r)

def main():
    model,=[d for d in json.loads((P/'holdout-models.json').read_bytes()) if d['path'].endswith('/Qwen3-0.6B')]
    from pathlib import Path
    config=ROOT/'.codex-tmp/weekend-1212/qwen3-config.json'
    assert sha(config)==model['config_sha256']
    c=json.loads(config.read_bytes())
    assert model['shards'] and not model['missing'] and model['tokenizer']
    assert c['tie_word_embeddings'] and not c['use_sliding_window'] and c['torch_dtype']=='bfloat16'
    assert c['num_attention_heads']==16 and c['num_key_value_heads']==8 and c['head_dim']==128
    assert c['hidden_size']==1024 and c['num_hidden_layers']==28 and c['hidden_act']=='silu'
    sources={}
    for cls,tokens in [('qwen3',('class Qwen3ForCausalLM','Qwen2MLP as Qwen3MLP',
         'self.q_norm(q_by_head)','self.k_norm(k_by_head)','self.rotary_emb(positions, q, k)',
         'self.attn(q, k, v)','self.lm_head = self.model.embed_tokens',
         'self.logits_processor(self.lm_head, hidden_states)','self.post_attention_layernorm(hidden_states, residual)')),
         ('qwen2',('class Qwen2MLP','self.act_fn(gate_up)','self.down_proj('))]:
        src='vllm/model_executor/models/'+cls+'.py'
        f=SOURCE/'026'/src
        assert sha(f)==json.loads((LOCAL/'026/manifest.json').read_bytes())['files'][src]['sha256']
        sources[src]=sha(f)
        for token in tokens:assert token in f.read_text('utf8'),token
    # Use only the catalog keys, never copy a previous decision or read any live receipt.
    catalog=P.parent/'composition-predictions-v3-20261212/glm-026.json'
    rows=[]
    for item in json.loads(catalog.read_bytes())['rows']:
        row={k:item[k] for k in ('internal_name','public_name','role','fidelity')}
        ok,why=classify(row)
        rows.append(dict(**row,state='EXPECTED_OPEN' if ok else 'EXPECTED_CLOSED',reason=why))
    assert len({r['internal_name'] for r in rows})==len(rows)==67
    result=dict(schema='dcat.prospective.v5',model=model['path'],config_sha256=model['config_sha256'],architecture=c['architectures'][0],
        image=IMAGES['026'],deployment=dict(tp=2,eager=True,prefix_cache=False,quantization=None,speculative=False),
        model_source=sources,geometry=dict(local_fia_columns=1024,residual_columns=1024,layers=28),cross_block_profile='8k',config=c,catalog_sha256=sha(catalog),rules_sha256=sha(__import__('pathlib').Path(__file__)),
        qualification_granted=False,counts=Counter(r['state'] for r in rows),rows=rows)
    out=P/'holdout-qwen3-026-v5.json'
    raw=(json.dumps(result,indent=2)+'\n').encode()
    if out.exists():assert raw==out.read_bytes(),'FROZEN_V5_CHANGED'
    else:out.write_bytes(raw)
    print(result['counts'],sha(out))
if __name__=='__main__':main()
