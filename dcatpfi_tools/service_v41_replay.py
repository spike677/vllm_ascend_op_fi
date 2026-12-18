"""Join read-only replay observations. Never make a write permit from them."""
from dataclasses import asdict

from fault_injection.b3.environment import fingerprint
from fault_injection.b3.service_v41_v2_rows import Step
from .service_replicas import natural, require, verify_identity


def _summary(axis):
    return dict(valid=axis.valid(), physical=axis.capacity, execution=list(axis.execution),
                # The raw keys, slot coordinates and input tokens stay in the Worker.
                digest=fingerprint(asdict(axis)))


def receipt(identity, step, *, generation, ordinal):
    require(isinstance(step, Step) and natural(generation) and natural(ordinal),
            'REPLAY_WITNESS')
    rep = identity['replica']
    return dict(boot=identity['boot'], rank=identity['rank'], run=rep['run'],
                generation=generation, ordinal=ordinal, engine=rep['engine'],
                plan=[step.cut, step.start, step.end], mode=step.mode,
                original=_summary(step.original), replay=_summary(step.replay),
                first_swa=_summary(step.first_swa) if step.first_swa is not None else None)


def review(front, by_engine, package, records, *, generation, ordinal):
    """Join a single observed DP step, never by arrival order or local rank."""
    require(front['api_count'] == 1 and front['api_index'] == 0
            and front['profile'] == 'v41' and set(by_engine) == {0, 1}
            and all(len(group) == front['width'] for group in by_engine.values())
            and natural(generation) and natural(ordinal), 'REPLAY_FRONT')
    groups = verify_identity(front, by_engine, package)
    ids = {w['rank']:w['identity'] for members in by_engine.values() for w in members}
    local = {row['rank']:row for row in records}
    require(len(local) == len(records) and set(local) == set(ids), 'REPLAY_MEMBERS')
    plans = set()
    summary = {}
    for engine, ranks in groups.items():
        proof = local[ranks[0]]
        plans.add(tuple(proof['plan']))
        fields = ('plan', 'mode', 'original', 'replay', 'first_swa')
        for rank in ranks:
            row = local[rank]
            require(row['boot'] == ids[rank]['boot'] and row['run'] == front['run']
                    and row['engine'] == engine and row['generation'] == generation
                    and row['ordinal'] == ordinal, 'REPLAY_STEP')
            require(all(row[k] == proof[k] for k in fields), 'REPLAY_TP')
        for phase in ('original', 'replay'):
            axis = proof[phase]
            require(natural(axis['valid']) and natural(axis['physical'])
                    and axis['valid'] <= axis['physical'], 'REPLAY_COUNTS')
        summary[engine] = {key:proof[key] for key in fields}

    require(len(plans) == 1, 'REPLAY_PLAN')
    for phase in ('original', 'replay'):
        expected = [summary[i][phase]['physical'] for i in (0, 1)]
        require(all(row[phase]['execution'] == expected for row in summary.values()), 'REPLAY_DP')
    compact = any(x['mode'] == 'local' for x in summary.values())
    for item in summary.values():
        short, base = item['replay'], item['original']
        mode = item['mode']
        require(mode in (('local','peer_only') if compact else ('original',)), 'REPLAY_MODE')
        if mode == 'local':
            require(short['valid'] <= base['valid'] and short['physical'] < base['physical'],
                    'REPLAY_REDUCTION')
        else:
            require(short['valid'] == base['valid'] and short['physical'] == base['physical'],
                    'REPLAY_NO_LOCAL_CHANGE')
        cut, start, end = item['plan']
        require(0 <= cut <= start < end and start-cut in (0,1), 'REPLAY_RANGE')
        first = item['first_swa']
        if mode == 'local' and start == cut:
            require(first is not None and all(first[k] == short[k] for k in
                    ('execution','valid','physical')), 'REPLAY_FIRST_SWA')
        else:
            require(first is None, 'REPLAY_EXTRA_SWA')
    return dict(run=front['run'], generation=generation, ordinal=ordinal,
                groups=groups, engines=summary, control_enabled=False,
                operator_consumption_proven=False, qualification_granted=False)
