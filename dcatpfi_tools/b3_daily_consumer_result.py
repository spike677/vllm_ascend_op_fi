"""Daily output evidence supplements, but never fabricates, reader counts."""
from .b3_inject_proof import ProofRejected, require


WARNING = 'DAILY_READER_UNRECOGNIZED_OUTPUT_CHANGED'


def downstream_change(baseline, fault, members):
    """Compare actual full-logits rows at shared generation positions, excluding IDs and metadata.

    This proves a request output changed; it does not prove each unclassified
    target's numerical reader. Row/owner/frame checks remain in inject proof.
    """
    def rows(stage):
        output = stage.get('output', {})
        ranks = output.get('logits', [])
        require(len(ranks) == len(members) and sorted(r.get('rank') for r in ranks) == sorted(members),
                'DAILY_DOWNSTREAM_LOGITS_RANKS_MISSING')
        maps = []
        for rank in ranks:
            mapped = {}
            for request in rank.get('requests', []):
                index = request.get('index')
                require(isinstance(index, list) and len(index) == 1 and type(index[0]) is int,
                        'DAILY_DOWNSTREAM_CHOICE_INVALID')
                require(index[0] not in mapped, 'DAILY_DOWNSTREAM_CHOICE_DUPLICATE')
                steps = request.get('steps', [])
                require(bool(steps) and all(step.get('request_row_join') is True for step in steps),
                        'DAILY_DOWNSTREAM_ROW_JOIN_MISSING')
                digests = [step.get('logits_sha256') for step in steps]
                require(all(isinstance(digest, str) and len(digest) == 64
                        and set(digest) <= set('0123456789abcdef') for digest in digests), 'DAILY_DOWNSTREAM_LOGITS_HASH_INVALID')
                mapped[index[0]] = digests
            require(mapped and sorted(mapped) == list(range(len(mapped))), 'DAILY_DOWNSTREAM_CHOICE_COVERAGE')
            maps.append(mapped)
        require(all(m == maps[0] for m in maps), 'DAILY_DOWNSTREAM_RANK_LOGITS_DIFFER')
        return maps[0]
    before, after = rows(baseline), rows(fault)
    require(set(before) == set(after), 'DAILY_DOWNSTREAM_CHOICE_CHANGED')
    changed = [i for i in before if any(a != b for a,b in zip(before[i],after[i]))]
    require(bool(changed), 'DAILY_CONSUMPTION_UNPROVEN_NO_DOWNSTREAM_CHANGE')
    return dict(status='OBSERVED', kind='common_generation_positions_full_logits_bytes',
                changed_choices=changed, scope='request_output_not_per_target',
                baseline=before, fault=after, members=list(members),
                reader_identity_proven=False)


def finalize(evidence, baseline, fault, members):
    if evidence['status'] != 'HIT_OBSERVED_CONSUMPTION_PARTIAL':
        return evidence
    observation = downstream_change(baseline, fault, members)
    return dict(evidence, code=WARNING, message='已注入，读取者未识别',
                downstream_observation=observation, consumer_counts_unchanged=True)
