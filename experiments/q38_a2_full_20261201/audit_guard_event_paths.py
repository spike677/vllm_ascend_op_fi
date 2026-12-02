"""Join immutable events to source-reviewed guards that dominate those events.

This is a source/control-flow proof, not a retroactively invented line trace.
Only the explicitly reviewed event families below are supported so far.
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RULES = {
    'external.row2_faulty_requant': dict(
        filename='effect_row2_faulty_requant.pending.json', field='readers',
        markers={'consumed_changed_body': True, 'device_read_complete': True, 'scale_reader_proven': True},
        source='src/demoncat/runtime/vllm_ascend/worker_extension/qwen38/weight_body_provider.py',
        guards=['WEIGHT_BODY_UNEXPECTED_MUTATION', 'WEIGHT_BODY_SCALE_READER_CHANGED']),
    'external.row14_int8_token_post': dict(
        filename='effect_row14_int8_token_post.pending.json', field='events',
        markers={'non_target_exact': True, 'applied': 1, 'consumed': 1, 'failed': 0},
        source='src/demoncat/runtime/vllm_ascend/worker_extension/qwen38/kv_rows_provider.py',
        guards=['ROW14_KEY_CACHE_LAYOUT', 'KV_ACTUAL_SLOTS_REQUIRED', 'KV_HYBRID_PAGE_LAYOUT_CHANGED',
                'KV_FULL_GROUP_MAPPING_UNREVIEWED', 'ROW14_NATIVE_WRITER_KEY_MAPPING_MISMATCH',
                'ROW14_CACHE_CPU_REFERENCE_MISMATCH', 'KV_READER_TABLE_OR_LENGTH_UNPROVEN',
                'KV_READER_SLOT_OUTSIDE_SEQUENCE', 'KV_READER_BYTES_CHANGED']),
    'external.row2_param_perturb': dict(
        filename='effect_row2_param_perturb.pending.json', field='readers',
        markers={'consumed_changed_body': True, 'device_read_complete': True, 'scale_reader_proven': True},
        source='src/demoncat/runtime/vllm_ascend/worker_extension/qwen38/weight_body_provider.py',
        guards=['WEIGHT_BODY_UNEXPECTED_MUTATION', 'WEIGHT_BODY_SCALE_READER_CHANGED']),
    'external.row40_in_block': dict(
        filename='effect_row40_in_block.pending.json', field='events',
        markers={'non_target_exact': True, 'applied': 1, 'consumed': 1, 'failed': 0},
        source='src/demoncat/runtime/vllm_ascend/worker_extension/qwen38/kv_misdirect_provider.py',
        guards=['ROW40_NESTED_WRITER_UNREVIEWED', 'ROW40_KV_LAYOUT',
                'ROW40_LEGAL_SLOT_REWRITE_REFUSED', 'ROW40_REQUEST_SLOT_HISTORY_INVALID',
                'ROW40_NO_PREVIOUS_OWNED_UNLEASED_SLOT', 'ROW40_NATIVE_WRITER_KV_MAPPING_MISMATCH',
                'ROW40_REDIRECTION_BYTES_MISMATCH']),
    'external.row12_lm_head_weight': dict(
        filename='effect_row12_lm_head_weight.pending.json', field='sampler_readers',
        markers={'consumed': True, 'eligible': True, 'failed': False},
        source='src/demoncat/runtime/vllm_ascend/worker_extension/qwen38/lm_head_provider.py',
        guards=['LM_HEAD_REAL_SAMPLER_LOGITS_REQUIRED', 'LM_HEAD_SAMPLER_VALUE_READER_UNPROVEN'])}


def build(directory):
    manifest_path = directory/'source_manifest.json'
    manifest_bytes = manifest_path.read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != '1e8293d015018b4714c91e387f43a656959ad9e70adae46a1b85a4e26bbd752f':
        raise ValueError('GUARD_EVENT_WRONG_WINDOW_MANIFEST')
    manifest = json.loads(manifest_bytes)
    index = json.loads((HERE/'guard-review-inventory-20261202.json').read_bytes())['guards']
    result = []
    for mechanism, rule in RULES.items():
        path = directory/rule['filename'];raw = path.read_bytes();record = json.loads(raw)
        source = ROOT/rule['source'];source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
        if manifest[rule['source']]['sha256'] != source_sha:
            raise ValueError('GUARD_EVENT_SOURCE_CHANGED')
        refs = []
        for ci, control in enumerate(record['control_sequence']):
            for ri, rank in enumerate(control.get('result', {}).get('ranks', [])):
                state = rank.get('response', {}).get('provider_state', {})
                events = state.get(rule['field'], [])
                qualified = [(i, e) for i, e in enumerate(events)
                             if all(e.get(k) == v for k, v in rule['markers'].items())]
                if qualified:
                    i, event = qualified[0]
                    ticket=rank['ticket']
                    if (ticket['worker']!=rank['worker'] or ticket['mechanism']!=mechanism
                            or ticket['owner']!=record['scopes'][0]['owner']):
                        raise ValueError('GUARD_EVENT_OWNER_OR_WORKER_MISMATCH')
                    refs.append(dict(rank=rank['worker']['rank'],owner=ticket['owner'],generation=ticket['generation'],
                        pointer=f'/control_sequence/{ci}/result/ranks/{ri}/response/provider_state/{rule["field"]}/{i}',
                        request_id=event['request_id'],event_count=len(qualified),markers=rule['markers']))
            if {r['rank'] for r in refs} == {0,1}:break
        if {r['rank'] for r in refs} != {0,1}:
            raise ValueError('GUARD_EVENT_TWO_RANKS_REQUIRED')
        guards=[]
        for code in rule['guards']:
            matched=[g for g in index if g['path']==rule['source'] and code in g['codes']]
            if len(matched)!=1:raise ValueError('GUARD_EVENT_INDEX_AMBIGUOUS:'+code)
            g=matched[0]
            guards.append(dict(code=code,line=g['line'],callable=g['callable'],
                disposition='DYNAMIC_RECOVERY_RESULT',
                proof='source-reviewed successful event path; not direct line tracing'))
        result.append(dict(mechanism=mechanism,source=rule['source'],source_sha256=source_sha,
            original=dict(path=path.relative_to(ROOT).as_posix(),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw)),
            events=refs,guards=guards))
    return dict(schema='dcat.model_guard_event_review.v1',qualification_granted=False,
        window='p1-1796215668890246130',source_manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        rows=result,coverage_limit='Only the listed reviewed event paths. Other guards and unentered branches remain unproved; no soft-return admission is granted.')


if __name__=='__main__':
    result=build(HERE/'evidence/guard-path-development')
    path=HERE/'guard-event-path-review-20261202.json'
    path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(dict(mechanisms=len(result['rows']),guard_sites=sum(len(r['guards']) for r in result['rows']))))
