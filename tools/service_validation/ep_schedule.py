"""Replay scheduled co-membership, never inferring physical row order from a dict."""
from collections import Counter, defaultdict
import json
import re

from ep_observation_review import review, steps
from replica_archive import check


def cohorts(pairs, usage):
    """For the fixed cold-start protocol verify whole prompts then single-token steps."""
    shapes = set()
    for row in usage:
        p, c = row['prompt_tokens'], row['completion_tokens']
        check(type(p) is int and p > 1 and type(c) is int and c > 1 and
              row['prompt_tokens_details']['cached_tokens'] == 0 and
              row['total_tokens'] == p + c, 'EP_COLD_PROTOCOL')
        shapes.add((p, c))
    check(len(shapes) == 1, 'EP_COLD_SHAPES')
    p, c = shapes.pop()
    expected = [p] + [1] * (c - 1)
    sources = {}
    by_id = defaultdict(list)
    groups = []
    histogram = Counter()
    for i, pair in enumerate(pairs, 1):
        check(len(pair) == 2, 'EP_SOURCE_COUNT')
        counts = []
        for src, row in enumerate(pair):
            active = steps(row)
            sched = row['scheduler']
            if not active:
                counts.append([])
                continue
            # sort_batch_req_ids may rearrange subsequent inputs. Retain the
            # scheduler's membership, not a guessed token-to-row mapping.
            counts.append(sorted(sched['counts']))
            for req, width in zip(sched['requests'], sched['counts'], strict=True):
                check(isinstance(req, str) and re.fullmatch('[0-9a-f]{64}', req)
                      and sources.setdefault(req, src) == src, 'EP_REQUEST_SOURCE')
                by_id[req].append(width)
        members = [len(v) for v in counts]
        same = [k for k, n in enumerate(members) if n > 1]
        shape = 'empty' if not any(members) else (
            'local_batch' if same else 'both_single' if all(members) else 'one_single')
        histogram[shape] += 1
        groups.append(dict(sequence=i, counts=counts, category=shape,
                           multiple_on=same, mixed_on=[k for k in same if len(set(counts[k])) > 1]))
    check(len(by_id) == len(usage) and all(w == expected for w in by_id.values()),
          'EP_REQUEST_SEQUENCE')
    return dict(requests_by_source=[list(sources.values()).count(k) for k in (0, 1)],
                widths_per_request=expected, histogram=dict(histogram),
                peak_members=[max(len(g['counts'][k]) for g in groups) for k in (0, 1)],
                mixed_steps=[g['sequence'] for g in groups if g['mixed_on']], groups=groups)


def schedule_review(files, report):
    checked = review(files, report)
    path = 'device/' + report['run'] + '-api-0/discovery-final.json'
    ranks = {x['rank']: x['ep_observation']['rows'] for x in json.loads(files[path])['status']}
    rows = [ranks[k] for k in checked['ordered_dp']]
    result = cohorts(zip(*rows, strict=True), [r for wave in report['waves']['usage'] for r in wave])
    check(result['requests_by_source'] == checked['requests_per_source'], 'EP_SCHEDULE_JOIN')
    return dict(**result, run=report['run'], archive=report['archive'], wheel=report['wheel'],
                ordered_dp=checked['ordered_dp'], site=checked['site'], sources=checked['sources'],
                http_choice_join=False, physical_row_order_verified=False,
                shared_scale_trigger_proven=False, injected=False, qualification_granted=False)
