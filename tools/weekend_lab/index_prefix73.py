"""Reconcile isolated 1536-token index probes with full prefill membership."""
from collections import defaultdict
import json
from pathlib import Path

from index_review52 import contrast, digest, require, validate
from service_review20 import OUTPUT, read_archive
from service_trial21 import SHARED, INDEX_WHEEL


def group(rows, target, prompts):
    """Identify members using complete prompts and actual slots, not request count."""
    members = [r for r in rows if all(r[k] == target[k] for k in (
        'phase', 'rank', 'deployment', 'topology', 'software', 'variant', 'layer',
        'case', 'forward', 'worker_step'))]
    members.sort(key=lambda r: r['slot'])
    size = target['batch']
    require([r['slot'] for r in members] == list(range(size)), 'SLOTS')
    require(len({r['choice'] for r in members}) == size, 'DUPLICATE')
    for r in members:
        validate(r)
        require(r['members'] == target['members'] and 0 <= r['choice'] < len(prompts),
                'MEMBER_INPUT')
        prompt = prompts[r['choice']]
        require(digest(prompt) == r['prefix'] and r['position'] + 1 == r['span_end'] == len(prompt)
                and r['span_start'] == 0, 'INCOMPLETE')
    require(sorted(r['prefix'] for r in members) == target['members'], 'MEMBER_SET')
    return [r['choice'] for r in members]


def analyze(tag):
    raw, hashes, info = read_archive(Path('.codex-tmp/dcat-blue-1215-service-' + tag))
    review = json.loads((OUTPUT / (tag + '-review.json')).read_bytes())
    require(info['archive'] == review['archive'] and info['build']['sha256'] == INDEX_WHEEL
            and not review['qualification_granted'], 'ARCHIVE')
    data, long = [], defaultdict(dict)
    for key, value in raw.items():
        if not key.startswith('device/index-rank-') or not key.endswith('.json') or key.endswith('/binding.json'):
            continue
        for row in json.loads(value):
            data.append(row)
            if row['position'] != 1535:
                continue
            validate(row)
            entry = long[row['variant'], row['rank']]
            require(row['case'] == 4 and row['phase'] not in entry and
                    (row['span_start'], row['span_end'], row['end_cmp'], row['topk']) == (0,1536,768,512),
                    'LONG_ROW')
            entry[row['phase']] = (row, hashes[key])
    variants = review['index_observation']['by_variant']
    require(set(long) == {(v, r) for v in variants for r in (0, 1)}, 'MISSING_ROW')
    proof = []
    for (name, rank), entry in sorted(long.items()):
        require(set(entry) == {'off','on','restored'}, 'PHASES')
        a, b, c = [entry[k][0] for k in ('off','on','restored')]
        delta = contrast(a,b,c,shared=name==SHARED,previous=name=='b3.row20.input_buffer_swap')
        record, = (x for x in review['validated'] if x['public']==variants[name]['public'])
        require(record['audit'] and record['recovered'] and record['mode']=='dcat', 'AUDIT')
        ids = {p: all(r[k] == list(range(512)) for k in ('raw','prepared','mla'))
               for p, (r, _) in entry.items()}
        result = dict(variant=name,rank=rank,choice=a['choice'],forward=a['forward'],
                      position=1535,visible=a['end_cmp'],prefix=a['prefix'],first_512_in_order=ids,
                      files={p:h for p, (_, h) in entry.items()},post_clean_delta=delta['post_clean'],
                      same_three_batches=delta['same_batch'],on_delta=delta['changed'],
                      changed_projected_query=a['projected_query']!=b['projected_query'],
                      selection=delta['selected'])
        if name == SHARED:
            prefix='device/attempt-0/shared_int8-dcat/index-'
            calls={p:json.loads(raw[prefix+p+'-4.json']) for p in entry}
            prompts=calls['off']['prompts']
            require(all(t['prompts']==prompts for t in calls.values()), 'REQUEST')
            members={p:group(data,r,prompts) for p,(r,_) in entry.items()}
            changed = all(a[k]!=b[k] for k in ('qmm_codes','qmm_scales','qmm_output'))
            counters, = [x['index_requests'][4] for x in record['ranks'] if x['rank']==rank]
            hit = (counters['hits']>0 and counters['attempts']==counters['consumed']
                   and counters['failed']==0 and counters['observed_max']>=b['batch'])
            same_on = members['off']==members['on'] and a['slot']==b['slot']
            result.update(members_in_slot_order=members, request_counts=counters,
                          tokens={p:t['tokens'][a['choice']] for p,t in calls.items()},
                          paired_off_on=same_on and delta['trigger_eligible'] and hit and changed,
                          strict_paired_long=variants[name].get('paired_long_proven'))
        proof.append(result)
    return dict(window=tag, archive=info['archive'], wheel=INDEX_WHEEL,
                observation_rows=len(data), complete_long_rows=3*len(proof),
                all_first_512=sum(sum(r['first_512_in_order'].values()) for r in proof),
                pre_selection_scores_observed=False, results=proof, qualification_granted=False)


if __name__=='__main__':
    print(json.dumps([analyze(tag) for tag in ('vi22','vi22p')], indent=2, sort_keys=True))
