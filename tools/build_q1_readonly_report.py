"""Generate Q1 metadata reports from retained originals; no network or devices."""
import collections
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / 'docs/v1.1-20261206/entry-audit-20261207'
TMP = ROOT / '.codex-tmp'
M = TMP / 'p1-qwen4-032/qwen4-config'


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(name, value):
    (D / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main():
    files = read(M / 'file-list.json')['Data']['Files']
    blobs = [f for f in files if f['Type'] == 'blob']
    assert len({f['Path'] for f in blobs}) == len(blobs)
    weights = [f for f in blobs if f['Path'].endswith('.safetensors')]
    assert len(weights) == 14
    rows = []
    for f in blobs:
        p = M / f['Path']
        verified = p.is_file() and sha(p) == f['Sha256']
        if p.is_file():
            assert verified, f['Path']
        rows.append(dict(path=f['Path'], bytes=f['Size'], sha256=f['Sha256'],
                         revision=f['Revision'], local_bytes_verified=verified,
                         evidence='DOWNLOADED_METADATA' if verified else 'REMOTE_METADATA_ONLY'))
    idx = read(M / 'quant_model_weights.safetensors.index.json')
    shards = []
    for f in weights:
        keys = [k for k, v in idx['weight_map'].items() if v == f['Path']]
        assert keys
        ple = sum('.ple.' in k for k in keys)
        shards.append(dict(path=f['Path'], bytes=f['Size'], tensors=len(keys), ple_tensors=ple,
                           content='ALL_PLE' if ple == len(keys) else 'NON_PLE' if not ple else 'MIXED'))
    assert {x['content'] for x in shards} == {'ALL_PLE', 'NON_PLE'}
    totals = dict(repository_bytes=sum(f['Size'] for f in blobs),
                  weight_file_bytes=sum(f['Size'] for f in weights),
                  tensor_payload_bytes=idx['metadata']['total_size'],
                  ple_shard_bytes=sum(f['bytes'] for f in shards if f['content'] == 'ALL_PLE'),
                  non_ple_shard_bytes=sum(f['bytes'] for f in shards if f['content'] == 'NON_PLE'))
    write('q1-model-file-manifest.json', dict(model='Eco-Tech/Qwen4-35B-A3B-w4a8',
        scope='REMOTE_METADATA_ONLY_FOR_WEIGHTS', listing_sha256=sha(M/'file-list.json'),
        index_sha256=sha(M/'quant_model_weights.safetensors.index.json'), totals=totals,
        files=rows, shards=shards, weights_downloaded=False))

    config = read(M / 'config.json')['text_config']
    quant = read(M / 'quant_model_description.json')
    layers = []
    for i, kind in enumerate(config['layer_types']):
        prefix = f'model.language_model.layers.{i}.'
        entries = {k[len(prefix):]: v for k, v in quant.items() if k.startswith(prefix)}
        pattern = collections.defaultdict(collections.Counter)
        for k, v in entries.items():
            if k.endswith('.weight'):
                pattern[re.sub(r'experts\.\d+\.', 'experts.*.', k)][v] += 1
        layers.append(dict(layer=i, attention=kind,
                           weights={k: dict(v) for k, v in sorted(pattern.items())},
                           other_quant_markers={k:v for k,v in entries.items() if k.endswith('.quant_type')}))
    assert len(layers) == 40
    counts = collections.Counter(v for k,v in quant.items() if k.endswith('.weight'))
    write('q1-layer-quantization.json', dict(group_size=quant['group_size'],
        config_sha256=sha(M/'config.json'), quant_description_sha256=sha(M/'quant_model_description.json'),
        weight_entry_counts=dict(counts), layers=layers,
        non_decoder_weights={k:v for k,v in quant.items() if k.endswith('.weight') and not k.startswith('model.language_model.layers.')},
        note='group_size=0 applies to MoE W4A8; PLE has its own group-32 INT8 table format.'))
    lines = ['# Q1：逐层量化表\n\n仅元数据；未下载或加载权重。完整路径及计数见 q1-layer-quantization.json。\n',
             '|层|Attention|投影|路由专家|共享专家|门控 residual|\n|---:|---|---|---|---|---|\n']
    for x in layers:
        projection = 'QSA q/k/v+indexer W8A8；o_proj FLOAT' if x['attention']=='full_attention' else 'GDN 投影 FLOAT'
        lines.append(f"|{x['layer']}|{x['attention']}|{projection}|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|\n")
    lines.append('\nLM-head、embedding 为 FLOAT；PLE 表为 INT8_SYM（独立 group-32 格式）。MTP 不配置 speculative_config 时不启用；权重目录含 MTP 不等于运行 MTP。\n'
                 '\n现有 C32/C33/C34 的量化权重范围依赖已审角色和真实消费。QSA 的 W8A8 q/k/v/indexer 是新角色候选，不能直接替代现有 o_proj 范围。当前可直接宣称覆盖的权重名字为 0；物理快照协议有复用潜力，仍需逐格式验证。\n')
    (D/'q1-layer-quantization.md').write_text(''.join(lines),encoding='utf-8')

    registry = TMP / 'p1-qwen4-032/registry-qwen4'
    summary = read(registry/'summary.json')
    index = read(registry/'index.json'); manifest = read(registry/'manifest.json')
    for filename, expected in [('index.json',summary['index_digest']),('manifest.json',summary['arm64_manifest_digest']),('config.json',summary['config_id'])]:
        assert 'sha256:'+sha(registry/filename) == expected
    assert summary['arm64_manifest_digest'] in [x['digest'] for x in index['manifests']]
    assert manifest['config']['digest'] == summary['config_id']
    installed = read(TMP/'p1q4/p1-qwen4-image/image-inspect.json')
    if isinstance(installed,list): installed=installed[0]
    assert installed['Id'] == summary['config_id']
    assert any(x.endswith('@'+summary['arm64_manifest_digest']) for x in installed['RepoDigests'])
    write('q1-image-identity.json',dict(index_digest=summary['index_digest'],
        arm64_manifest_digest=summary['arm64_manifest_digest'],config_id=installed['Id'],
        docker_repo_digests=installed['RepoDigests'], literal_repo_digest_equals_requested_index=False,
        verified_parent_child_config_chain=True, matches_owner_reported_index_and_image_id=True,
        owner_report_not_independent_yellow_original=True))

    prediction=read(D/'p1-qwen4-prerequisite-prediction-65.json')
    prediction.update(scope='Q1_PINNED_QWEN4_IMAGE_AND_MODELSCOPE_METADATA',
                      source_model_manifest='q1-model-file-manifest.json',
                      actual_cross_environment_counts=dict(direct_reuse=0,data_only=0,code_change=0,new_development=0,unavailable=0,insufficient_evidence=65),
                      note='Counts below are static prerequisites, not live compatibility; no Qwen4 model has been loaded.')
    for row in prediction['rows']:
        row['actual_yellow_status']='PAUSED_BY_OWNER'
        row['target']='124_OFFICIAL_QWEN4_IMAGE_MODELSCOPE_W4A8'
    assert len(prediction['rows'])==65 and not any(x['enabled'] for x in prediction['rows'])
    write('q1-prediction-65.json',prediction)
    lines=['# Q1：65 名静态预测\n\n全部为现场证据不足，未授予开启资格。静态前提分类不等于实测不可用。\n',
           '|名字|能力族|静态前提|原因|\n|---|---|---|---|\n']
    for row in prediction['rows']:
        lines.append('|'+ '|'.join(str(row[k]).replace('|','/') for k in ('public_name','capability_family','prediction','reason'))+'|\n')
    (D/'q1-prediction-65.md').write_text(''.join(lines),encoding='utf-8')

    g=read(TMP/'p1q4/p1-qwen4-check/ca64/source-guards.json')
    write('q1-source-guard-impact.json',dict(checks=g['stack_checks'],
        actual_path_associations=g['capabilities'],separate_kv_release_checks=g['separate_engine_fixed_byte_checks'],
        foundation_note=g['foundation_note'],source_receipt_sha256=sha(TMP/'p1q4/p1-qwen4-check/ca64/source-guards.json')))
    lines=['# Q1：15 条源码守卫及名字关联\n\n13 拒绝、1 可接受、1 路径缺失。下列名字是契约依赖关联，不等于该名字实测必经此守卫；逐名初始化路径另见 JSON 的 actual_path_associations。\n',
           '|守卫|结果|关联契约|关联名字|\n|---|---|---|---|\n']
    for x in g['stack_checks']:
        lines.append(f"|{x['key']}|{x['verdict']}|{', '.join(x['contract_ids'])}|{', '.join(x['contract_dependent_names_not_guard_call_sites']) or '无当前公开名依赖'}|\n")
    (D/'q1-source-guard-impact.md').write_text(''.join(lines),encoding='utf-8')
    resource=TMP/'q1-resources-final'
    write('q1-resource-originals-sha256.json',{p.name:sha(p) for p in sorted(resource.iterdir()) if p.is_file()})
    write('q1-generated-validation.json',dict(status='PASSED',metadata_rows=len(rows),weight_shards=len(weights),
          decoder_layers=len(layers),public_names=len(prediction['rows']),guard_checks=len(g['stack_checks']),
          metadata_hashes_verified=True,image_chain_verified=True,product_modified=False,devices_used=False))
    print(json.dumps(dict(totals=totals,validation='PASSED'),ensure_ascii=False))


if __name__ == '__main__':
    main()
