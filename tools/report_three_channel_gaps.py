"""Derive QSA/MoE observation gaps from sealed originals, without qualification."""
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path

from review_three_channel_capture import review, tensors

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf8')


def scope(event, api_calls):
    names = [event.get('name', ''), event.get('site', ''), *event.get('module_stack', [])]
    parent = event.get('parent_api_call')
    seen = set()
    while parent in api_calls and parent not in seen:
        seen.add(parent)
        api = api_calls[parent]
        names.append(api.get('site', ''))
        parent = api.get('parent_api_call')
    text = ' '.join(names).lower()
    # An event can belong to both observations; never sum these as consumption.
    return [group for group, markers in (
        ('QSA', ('qsa', 'indexer', 'index_qk_proj', 'qkv_proj')),
        ('MoE', ('moe', 'experts')),
    ) if any(marker in text for marker in markers)]


def summarize(events):
    apis = {e['call_id']: e for e in events if e['kind'] == 'api_begin'}
    groups = {}
    for group in ('QSA', 'MoE'):
        rows = [e for e in events if group in scope(e, apis)]
        calls = [e for e in rows if e['kind'] == 'api_begin']
        operators = [e for e in rows if e['kind'] == 'operator']
        cache = [e for e in operators if any(s in e.get('name', '').lower()
                 for s in ('cache', 'scatter', 'reshape_and', 'sparse_attention'))]
        groups[group] = dict(
            attribution='OBSERVED_SITE_AND_PARENT_API_CHAIN',
            channels=dict(Counter(e['channel'] for e in rows)),
            kinds=dict(Counter(e['kind'] for e in rows)),
            api_calls=dict(sorted(Counter(e['site'] for e in calls).items())),
            operators=dict(sorted(Counter(e['name'] for e in operators).items())),
            module_outputs=dict(sorted(Counter(e['site'] for e in rows if e['kind']=='module_output').items())),
            cache_named_events=[dict(sequence=e['sequence'], frame=e.get('frame'), name=e['name'],
                schema=e.get('schema'), inputs=list(tensors(e.get('inputs'))),
                outputs=list(tensors(e.get('outputs')))) for e in cache[:32]],
            cache_named_event_count=len(cache),
            cache_owner_semantics='NOT_ESTABLISHED_BY_OPERATOR_NAME',
            mutation_consumption_proven=False, restoration_proven=False,
        )
    return groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--candidate', default='p3-core-r3-20261210')
    args = parser.parse_args()
    assert args.candidate.replace('-', '').isalnum()
    checked = review(args.root)
    candidate = ROOT/'.codex-tmp/contracts-candidates'/args.candidate
    identity = json.loads((candidate/'prepare.json').read_bytes())
    assert sha(candidate/'source-manifest.json') == identity['source_manifest_sha256']
    manifest = json.loads((candidate/'source-manifest.json').read_bytes())
    relative = 'fault_injection/b3/role_observations.py'
    module_path = candidate/'source'/relative
    assert sha(module_path) == manifest[relative]
    spec = importlib.util.spec_from_file_location('fixed_role_observations', module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    events = {0: [], 1: []}
    for page in sorted(args.root.glob('capture-page-*.json')):
        for row in json.loads(page.read_bytes())['ranks']:
            events[row['rank']].extend(row['events'])
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    for rank in (0, 1):
        rows = events[rank]
        facts = module.candidate_facts(rows, complete=True, rank=rank)
        observation = args.output/('role-observations-rank%d.json' % rank)
        write(observation, dict(schema='dcat.role-observations.v1', rank=rank, complete=True, events=rows))
        facts_path = args.output/('candidate-facts-rank%d.json' % rank)
        write(facts_path, facts)
        results.append(dict(rank=rank, channels=dict(Counter(e['channel'] for e in rows)),
            groups=summarize(rows), candidate_sites=len(facts), candidate_facts=facts,
            observations_file=observation.name, observations_sha256=sha(observation),
            candidate_facts_file=facts_path.name, candidate_facts_sha256=sha(facts_path)))
    result = dict(schema='dcat.p3.three-channel-gaps.v1',
        evidence_root=str(args.root), raw_manifest_sha256=sha(args.root/'SHA256SUMS.json'),
        candidate=args.candidate, candidate_manifest_sha256=identity['source_manifest_sha256'],
        analysis_tool_sha256=sha(Path(__file__)), review_status=checked['status'],
        ranks=results, injection_executed=False, qualification_granted=False,
        conclusion='Read-only facts nominate targets; semantic layout, injected consumption and recovery remain separate checks.')
    write(args.output/'gap-facts.json', result)
    print(json.dumps(dict(review_status=result['review_status'], ranks=[
        dict(rank=r['rank'], channels=r['channels'], candidate_sites=r['candidate_sites'],
             groups={g: dict(channels=x['channels'], api_sites=len(x['api_calls']),
                 operator_names=len(x['operators']), cache_events=x['cache_named_event_count'])
                 for g,x in r['groups'].items()}) for r in results]), ensure_ascii=False))


if __name__ == '__main__':
    main()
