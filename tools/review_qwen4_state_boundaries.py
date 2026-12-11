"""Source-bound worklist for QSA/GDN/router; never claims live injection."""
import ast
import hashlib
import json
from pathlib import Path
from prepare_p3_static_sources import SOURCE, LOCAL

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs/v1.1-20261206/entry-audit-20261207/weekend-20261211'


def source(relative, symbol):
    path = SOURCE / 'qwen4' / relative
    raw = path.read_bytes()
    manifest = json.loads((LOCAL / 'qwen4/manifest.json').read_bytes())['files']
    assert hashlib.sha256(raw).hexdigest() == manifest[relative]['sha256']
    node = ast.parse(raw)
    for part in symbol.split('.'):
        found = [x for x in node.body if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and x.name == part]
        assert len(found) == 1, (relative, symbol, part)
        node = found[0]
    lines = raw.decode().splitlines()
    return dict(path=relative, symbol=symbol, sha256=hashlib.sha256(raw).hexdigest(),
                start_line=node.lineno, end_line=node.end_lineno,
                excerpt_sha256=hashlib.sha256('\n'.join(lines[node.lineno-1:node.end_lineno]).encode()).hexdigest())


def main():
    qsa = 'vllm_ascend/models/qwen4_exp/qsa.py'
    rows = [
        dict(area='HC_NORM_PROXY', status='NOT_IMPLEMENTED',
             boundaries=[('vllm_ascend/models/qwen4_exp/hc_fused.py', 'AscendTextGatedResidual.mix'),
                         ('vllm_ascend/models/qwen4_exp/hc_fused.py', 'AscendTextGatedResidual.combine_and_mix')],
             reason='mix returns residual, mixed projection and injection weights. Internal RMS normalization is fused; a forward hook is not the mix boundary.',
             required='Named mixed-output proxy must preserve tuple members 0/2, bind real mix/combine_and_mix paths, distinguish the NZ/decomposed branch, and prove the next attention/MoE consumer. It is not a standalone RMSNorm perturbation.'),
        dict(area='QSA_MAIN_KV', status='ADAPTER_MISSING',
             boundaries=[(qsa, 'AscendQwen4ExpQSAAttention._run_qsa'),
                         (qsa, 'AscendQwen4ExpQSAAttention._can_fuse_main_kv_store'),
                         (qsa, 'AscendQSAImpl.do_kv_cache_update'),
                         (qsa, 'AscendQSAImpl._dispatch_qsa'),
                         ('vllm_ascend/models/qwen4_exp/lightning_indexer.py', 'qsa_select_paged_tokens_lightning_v2')],
             reason='Main KV has a separate store path and a LightningIndexerV2 pack-and-store path; ordinary reshape_and_cache/forward_impl wrappers do not cover both.',
             required='Bind actual main cache tuple and both writer paths. Join request token rows, logical positions, slot_mapping, block_table and selected indices before GBSA; preserve padding and all unrelated requests. Reuse the reviewed all-worker reset only after drain, never claim reset is injection evidence.'),
        dict(area='QSA_INDEXER', status='ADAPTER_MISSING',
             boundaries=[(qsa, 'AscendQSAIndexer._update_and_compress'),
                         (qsa, 'AscendQSAIndexer.normalize_compressed_keys'),
                         (qsa, 'AscendQSAIndexer._select'),
                         ('vllm_ascend/models/qwen4_exp/lightning_indexer.py', 'qsa_select_paged_tokens_lightning_v2')],
             reason='Raw key ring, optional RoPE-position words and compressed keys have different lifetimes. Compression may fuse normalization, RoPE and store.',
             required='Separate raw-key and compressed-key fault variants; never overwrite RoPE-position words. Prove compressed slot/ratio ownership, actual LightningIndexer read, selected-group changes and downstream GBSA consumption. A real later ring write supersedes an old snapshot; no stale restore.'),
        dict(area='GDN_RECURRENT_STATE', status='ADAPTER_MISSING',
             boundaries=[('vllm_ascend/attention/gdn.py', 'AscendGatedDeltaNetAttention._forward_core'),
                         ('vllm_ascend/attention/gdn.py', 'AscendGatedDeltaNetAttention._chunk_gated_delta_rule_fused'),
                         ('vllm_ascend/attention/gdn.py', 'AscendGatedDeltaNetAttention.get_state_shape')],
             reason='Convolution and SSM state are in-place recurrent pools, with prefill/chunk and decode/fused-recurrent branches. Existing KV page injection is not a recurrence-state adapter.',
             required='Join each real state index to its request, distinguish convolution/SSM state and prefill/decode readers, and prove no shared state slot. Restore only through completed reader/drain and reviewed full state reset. The previous zero/reset check does not prove fault effectiveness.'),
        dict(area='ROUTER_ROW13', status='ADAPTER_MISSING',
             boundaries=[('vllm/model_executor/models/qwen3_next.py', 'Qwen3NextSparseMoeBlock.forward'),
                         ('vllm_ascend/ops/fused_moe/fused_moe.py', 'AscendMoERunner._compute_router_logits'),
                         ('vllm_ascend/ops/fused_moe/fused_moe.py', 'AscendMoERunner._apply_router_linear')],
             reason='The outer experts call passes hidden_states in the argument named router_logits; the actual gate projection is computed inside the Ascend runner.',
             required='Inject only completed floating gate scores before the actual selector; trace selected expert IDs/weights and dispatch row ownership in the same layer and step. Cover direct and overlap router paths; the outer router_logits argument is not an acceptable score boundary.'),
    ]
    for row in rows:
        row['source_evidence'] = [source(*entry) for entry in row.pop('boundaries')]
        row['injection_verified'] = False
        row['qualification_granted'] = False
    output = dict(schema='dcat.qwen4.state-boundary-review.v1', image='qwen4',
                  current_scope=dict(eager=True, tp=2, pp=1, dp=1, pcp=1, dcp=1, speculative=False),
                  rows=rows, source_only=True, qualification_granted=False)
    path=OUT/'qwen4-state-boundary-review-20261212.json'
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    print(json.dumps(dict(path=path.name, areas=len(rows), sha256=hashlib.sha256(path.read_bytes()).hexdigest())))


if __name__ == '__main__':
    main()
