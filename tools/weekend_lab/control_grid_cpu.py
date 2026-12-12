"""CPU checks for the frozen control identity validator and a proposed host check.
Uses synthetic group receipts only. No RPC, scheduling or qualification changes.
"""
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
import zipfile
from image_stage import P

KIT = '7e161ce5896d690d646383d6f6b24b0ea58bcbfa522692d1732994e1b77d1e16'
MODULE = 'da8a50f76713a8222a14693ba07772e09e11d9a729449bb9107456ee27da7624'


def installed_check():
    kit = (P/'yellow-a3/v4-trial-r1.zip').read_bytes()
    assert sha256(kit).hexdigest() == KIT
    with zipfile.ZipFile(BytesIO(kit)) as z:
        wheel, = [f for f in z.namelist() if f.startswith('candidate/') and f.endswith('.whl')]
        with zipfile.ZipFile(BytesIO(z.read(wheel))) as w:
            path = 'fault_injection/b3/control_topology.py'
            raw = w.read(path)
    assert sha256(raw).hexdigest() == MODULE
    ns = {}
    exec(compile(raw, path, 'exec'), ns)
    return ns['review_identities']


def fixture(dp, tp, ep):
    world = list(range(dp*tp))
    # Non-contiguous group ordering tests membership rather than rank arithmetic.
    groups = [world[i::dp] for i in range(dp)]
    rows, plan = [], {}
    for engine, group in enumerate(groups):
        for local, rank in enumerate(group):
            spec = dict(engine=engine, boot=f'worker-{rank}', epoch=7,
                        members=world, data_members=group, local_rank=local,
                        ep_members=world[::-1] if ep else None,
                        ep_local=len(world)-1-rank if ep else None)
            plan[rank] = deepcopy(spec)
            rows.append(dict(ok=True, rank=rank, value=dict(**spec,
                        frame=engine*11, requests=[f'engine-{engine}:req-{i}' for i in range(engine+1)])))
    return plan, deepcopy(rows)


def proposed(check, plan, rows):
    control = check(rows)
    if set(control) != set(plan):
        raise ValueError('PARTIAL_DEPLOYMENT')
    frames = {}
    for row in rows:
        item = row['value']
        for field, expected in plan[row['rank']].items():
            if json.dumps(item.get(field)) != json.dumps(expected) or field not in item:
                raise ValueError('DEPLOYMENT_CHANGED_' + field)
        slot = item['engine']
        frame = (item['frame'], item['requests'])
        if frames.setdefault(slot, frame) != frame:
            raise ValueError('TP_REQUEST_OR_STEP_MISMATCH')
    return len(frames)


def variants(rows, tp, ep):
    yield 'omitted', rows[:-1]
    yield 'duplicate', rows[:-1] + rows[:1]
    bad = deepcopy(rows)
    bad[0]['ok'] = False
    yield 'refusal', bad
    # All surviving workers agree on an incomplete world.
    bad = deepcopy(rows[tp:] if len(rows) > tp else rows[1:])
    ids = [r['rank'] for r in bad]
    for row in bad:
        v = row['value']
        v['members'] = ids
        v['data_members'] = [i for i in v['data_members'] if i in ids]
        v['local_rank'] = v['data_members'].index(row['rank'])
    yield 'narrowed_world', bad
    for key, val in [('boot','restarted'),('epoch',6),('local_rank',-1),('engine',99),
                     ('ep_members',None if ep else [0]),('ep_local',-1)]:
        bad = deepcopy(rows)
        bad[0]['value'][key] = val
        yield key, bad
    if tp > 1:
        for key, val in [('frame',123),('requests',['foreign'])]:
            bad = deepcopy(rows)
            bad[0]['value'][key] = val
            yield key, bad


def check_all():
    check = installed_check()
    results = []
    for dp,tp in [(1,8),(2,4),(4,4),(2,8),(8,1)]:
        for ep in (False, True):
            plan, rows = fixture(dp,tp,ep)
            assert proposed(check, plan, rows[::-1]) == dp
            rejections = {}
            for name, bad in variants(rows,tp,ep):
                try:
                    check(bad)
                except ValueError as exc:
                    rejections[name] = dict(source='wheel', reason=str(exc))
                    continue
                try:
                    proposed(check, plan, bad)
                except ValueError as exc:
                    rejections[name] = dict(source='proposed_fixture_only', reason=str(exc))
                else:
                    raise AssertionError(name)
            assert len(rejections) == (12 if tp > 1 else 10)
            results.append(dict(dp=dp,tp=tp,ep=ep,synthetic_workers=len(rows),negative=rejections))
    record = dict(kit=KIT,module=MODULE,synthetic_only=True,product_dp_verified=False,
                  qualification_granted=False,cases=results)
    (P/'control-grid-cpu.json').write_bytes((json.dumps(record,indent=2)+'\n').encode())
    from collections import Counter
    print(len(results), Counter(e['source'] for r in results for e in r['negative'].values()))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('requires assertions')
    check_all()
