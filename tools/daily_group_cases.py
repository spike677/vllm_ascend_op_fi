"""Host-only profiles for the remaining P2 groups; no Worker/math changes."""
import importlib
import json


GROUPS = {
    'weights': ('contract_b_parameter_cases',),
    'logits': ('contract_b_logits_cases',),
    'communication': ('contract_b_collective_cases',),
    'attention': ('contract_c_attention_cases', 'contract_c_alias_cases'),
    'kv_post': ('contract_c_kv_cases',),
    'kv_pre': ('contract_c_pre_rope_cases',),
    'kv_misdirect': ('contract_c_misdirect_cases',),
}


def names(group):
    modules = [importlib.import_module(n) for n in GROUPS[group]]
    result = tuple(n for m in modules for n in m.NAMES)
    assert len(result) == len(set(result)), 'DAILY_GROUP_DUPLICATE_NAME'
    return result


def originals(group):
    import contract_readonly_window as w
    records, identities = {}, {}
    for module_name in GROUPS[group]:
        module = importlib.import_module(module_name)
        part = module.originals()
        assert not set(records).intersection(part), 'DAILY_GROUP_DUPLICATE_ORIGINAL'
        records.update(part)
        path = w.ROOT / 'c22-original-manifests-review.json'
        for key, row in json.loads(path.read_bytes()).items():
            if key in identities:
                assert identities[key]['sha256'] == row['sha256'], 'DAILY_GROUP_REFERENCE_IDENTITY'
            identities[key] = row
    w.save('c22-original-manifests-review.json', identities)
    assert set(records) == set(names(group))
    return records


def check_counts(group, name, query, fault, *, members=(0, 1)):
    assert members and len(set(members))==len(members), 'DAILY_GROUP_MEMBERS'
    assert sorted(r['rank'] for r in query['ranks']) == sorted(members), 'DAILY_GROUP_RANKS'
    if group.startswith('kv_'):
        module = importlib.import_module(GROUPS[group][0])
        module.check_counts(query, fault)
        return
    for row in query['ranks']:
        value = row['value']
        assert row['ok'] and value['targets'] and not value['failure'], 'DAILY_GROUP_TARGET_FAILURE'
        for target in value['targets']:
            assert target['failed'] == 0 and target['consumed'] > 0, 'DAILY_GROUP_NO_CONSUMER'
            if group != 'weights':
                assert target['applied'] == target['consumed'], 'DAILY_GROUP_COUNT_MISMATCH'
            elif target['applied'] == 0:
                guards = value.get('vocabulary_guards', {})
                assert name == 'lm_head.vocabulary_collapse' and guards and set(guards.values()) == {
                    'TARGET_VOCAB_ROWS_OWNED_BY_OTHER_RANK'}, 'DAILY_GROUP_NONOWNER_UNPROVEN'
            else:
                assert target['applied'] > 0, 'DAILY_GROUP_WEIGHT_NOT_WRITTEN'


def check_physical_restoration(group, before, clean):
    if group == 'weights':
        assert before is not None, 'DAILY_GROUP_WEIGHT_SNAPSHOT_MISSING'
        importlib.import_module(GROUPS[group][0]).recovery(before, clean)
