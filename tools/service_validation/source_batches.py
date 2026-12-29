"""Cross-check DP2 shared-scale claims against archived source schedules.

Scope is the already-reviewed non-SP AllGather path. Count source batches
once per layer and step, irrespective of how many experts or workers read
the routed copy. This tool is offline and cannot grant an activation.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import tarfile

from tools.service_validation.expert_observations import _check


def source_domains(records, group, allocation, k):
    """One decoded AllGather layer/step. Distinguish source batches from expert fanout."""
    from fault_injection.b3.service_expert_join import shared_read, roster

    _check(len(group) == len(records) == len(allocation) and len(set(group)) == len(group),
           'DOMAIN_GROUP')
    extent = records[0]['extent']
    ids = records[0]['ids']
    _check(all(r['extent'] == extent and r['step'] == records[0]['step'] and r['ids'] == ids
               and r['reads'][0]['role'] == 'w13' and r['reads'][0]['consumer_reads'] == 1
               and r['reads'][1]['role'] == 'w2' and r['reads'][1]['changed'] == 0
               for r in records) and len(ids) == len(group) * extent, 'DOMAIN_STEP')
    owner = {}
    for i, slots in enumerate(allocation):
        for slot in slots:
            _check(slot not in owner, 'DOMAIN_PLACEMENT')
            owner[slot] = i
    shared_read(records)
    origins, spans = roster(records, group, extent)
    batches = []
    for engine, record in enumerate(records):
        frame = record['frame']
        if frame['dummy']:
            continue
        subsets = []
        routed = [0] * len(group)
        for seq in spans:
            if origins[seq.start][0] != engine:
                continue
            experts = set()
            for row in ids[seq.start:seq.stop]:
                _check(len(row) == len(set(row)) == k and all(i in owner for i in row), 'DOMAIN_EXPERT')
                experts.update(row)
                for expert in row:
                    routed[owner[expert]] += 1
            subsets.append(experts)
        _check(len(subsets) == len(frame['requests']) > 0, 'DOMAIN_REQUESTS')
        evidence = [next(d for d in r['reads'][0]['domains'] if d['engine'] == engine)
                    for r in records]
        _check([d['local'] for d in evidence] == routed, 'DOMAIN_FANOUT')
        codes = sum(d['codes'] for d in evidence)
        changes_to_scale = sum(d['scales'] for d in evidence)
        changed = sum(d['changed'] for d in evidence)
        # Pairwise-disjoint expert sets leave no expert shared by even two requests.
        disjoint = len(subsets) > 1 and sum(map(len, subsets)) == len(set.union(*subsets))
        batches.append(dict(engine=engine, requests=len(subsets), tokens=frame['total'],
                            scale=evidence[0]['scale_bits'], routed=routed, changed=changed,
                            codes=codes, scales=changes_to_scale, disjoint=disjoint))
    return batches


def summarize(query, dispatch):
    from fault_injection.b3.service_expert_layers import decode_layers

    place = dispatch['placement']
    group = place['ep']
    slots = place['slots']
    paths = dispatch['paths']
    ids = query['identity']
    _check(dispatch['mode'] == 'shared_int8' and dispatch['scale_domain'] == 'source_engine_valid_batch.1'
           and len(group) == len(ids) == 2 and len(set(group)) == 2
           and [s['rank'] for s in ids] == group == [r['rank'] for r in query['ranks']]
           and all(s['tp'] == [rank] and s['ep'] == group and s['replica']['engine'] == i
                   for i, (s,rank) in enumerate(zip(ids,group)))
           and place['physical_to_logical'] == list(range(place['logical_count']))
           and sorted(x for part in slots for x in part) == place['physical_to_logical'],
           'SOURCE_TOPOLOGY')
    reports = [r['value']['report'] for r in query['ranks']]
    _check(all(r['ok'] and not rep['first_failure'] and rep['attempts']['failed'] == 0
               for r,rep in zip(query['ranks'],reports)), 'SOURCE_READ')
    if len(paths) > 1:
        per_rank = [decode_layers(rep,rank,paths) for rank,rep in zip(group,reports)]
    else:
        per_rank = [[rep['records']] for rep in reports]
    _check(all(len(v) == len(paths) for v in per_rank) and len(paths)>0, 'SOURCE_LAYERS')
    counts = Counter()
    cases = []
    for path, *layers in zip(paths,*per_rank,strict=True):
        _check(all(len(v)==r['completed_steps'] for v,r in zip(layers,reports)), 'SOURCE_STEPS')
        steps = set()
        for records in zip(*layers,strict=True):
            seq = records[0]['step']
            _check(seq not in steps, 'DUPLICATE_STEP')
            steps.add(seq)
            batches = source_domains(records, group, slots, dispatch['k'])
            if len(batches)==2 and all(b['requests']==1 for b in batches):
                counts['two_single_schedulers'] += 1
            if len(batches)==2 and all(b['requests']>1 for b in batches):
                counts['two_multi_schedulers'] += 1
                counts['distinct_peak_words'] += int(batches[0]['scale']!=batches[1]['scale'])
            for b in batches:
                counts['single' if b['requests']==1 else 'multi'] += 1
                for key in ('codes','scales','changed'):
                    counts[key] += b[key]
                if b['disjoint'] and b['codes']:
                    cases.append(dict(path=path,step=seq,**b))
    _check(counts['changed']==sum(r['changed']['w13'] for r in reports)
           and all(r['changed']['w2']==0 for r in reports), 'SOURCE_TOTALS')
    return dict(layers=len(paths), totals=dict(counts), disjoint_changes=cases)


def replay(folder, reference):
    """Use the reviewed archive, never the first or a sum of cumulative queries."""
    raw = Path(reference).read_bytes()
    review = json.loads(raw)
    archive = Path(folder)/'evidence.tar.gz'
    with archive.open('rb') as f:
        from hashlib import file_digest
        _check(file_digest(f,'sha256').hexdigest()==review['archive'], 'ARCHIVE')
    variants = [c for c in review['cycles'] if c['public']=='quant.batch_scale_crowding']
    _check(len(variants)==2 and {c['program'] for c in variants}=={'dcat','dcatpfi-registry'}
           and all(c['states_restored'] for c in variants) and not review['qualification_granted'],
           'SOURCE_REVIEW')
    receipts = {}
    with tarfile.open(archive,'r:gz') as tar:
        def load(key):
            payload = tar.extractfile('device/'+key+'.json').read()
            return json.loads(payload), sha256(payload).hexdigest()

        for c in variants:
            tag = ('dcat' if c['program']=='dcat' else 'cfe')+'-batch_scale_crowding-'
            name = tag+'query-'+str(len(c['waves'])-1)
            opened, first = load(tag+'open')
            query, last = load(name)
            _check(query['active_key']==opened['active_key'] and query['service']==review['run']
                   and query['active_key']['key']==[review['run'],query['active_key']['owner'],
                                                  c['generation'],c['variant']]
                   and opened['evidence']['operation']==c['operation'][0]
                   and query['exit_code']==opened['exit_code']==0,'SOURCE_ACTIVATION')
            sites = opened['evidence']['discovery']
            dispatch = sites[str(query['identity'][0]['rank'])]['dispatch']
            _check(len(sites)==len(query['identity']) and all(
                sites[str(w['rank'])]['dispatch']==dispatch for w in query['identity']), 'SOURCE_SCOPE')
            receipts[c['program']] = dict(open_sha=first, query=name+'.json', query_sha=last,
                                          **summarize(query,dispatch))
    return dict(review_sha=sha256(raw).hexdigest(),archive=review['archive'],wheel=review['wheel'],
                run=review['run'],entries=receipts,qualification_granted=False)
