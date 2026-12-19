"""Bounded lossless receipts for a stack of AllGather readers.

The step number belongs to the scheduler. A step can visit multiple
independent expert modules. Retain the signed inverse map for each visit.
Only metadata is serialized. No tensors, token IDs or weight data.
"""
import base64
import hashlib
import json
import zlib

from .service_projection import require
from .service_expert_pages import PAGE_BYTES, partition


# Old two-worker replies have one page per rank. A verified clean prefix
# may refer to the same rank's final stream. The four-worker adapter can
# page the signed layers, preserving raw limits and one transaction.
WIRE_PER_WORKER = PAGE_BYTES
RAW_PER_LAYER = 2 * 1024 * 1024
RAW_PER_WORKER = 48 * 1024 * 1024
STEP_LIMIT = 96


def _natural(value):
    return type(value) is int and value >= 0


def _payload(epoch, rank, paths, rows):
    return json.dumps([epoch, rank, paths, rows], sort_keys=True,
                      allow_nan=False, separators=(',', ':')).encode()


def _check_step(paths, rows, step):
    require(0 < step <= STEP_LIMIT and len(paths) == len(set(paths)) == len(rows)
            and paths and all(type(k) is str and k for k in paths), 'EP_LAYER_SET')
    first = rows[0]
    require(all(rec['step'] == step and rec['frame'] == first['frame']
                and rec['extent'] == first['extent'] and rec['frame_hash'] == first['frame_hash']
                and rec['returned'] == first['returned'] for rec in rows), 'EP_LAYER_BATCH')


def step_digest(epoch, rank, paths, rows, step):
    _check_step(paths, rows, step)
    return hashlib.sha256(_payload(epoch, rank, paths, rows)).hexdigest()


def encode_frame(raw):
    require(0 < len(raw) <= RAW_PER_LAYER, 'EP_LAYER_RAW')
    packed = base64.b64encode(zlib.compress(raw, 6)).decode('ascii')
    return dict(size=len(raw), sha256=hashlib.sha256(raw).hexdigest(), data=packed)


def encode_layers(epoch, rank, paths, layers, *, columns=False):
    """Use one compression stream per module. A late dummy only extends step hashes."""
    require(0 < len(paths) == len(layers) and len(layers[0]) <= STEP_LIMIT, 'EP_LAYER_COUNT')
    records = [step_digest(epoch, rank, paths, rows, i)
               for i, rows in enumerate(zip(*layers, strict=True), 1)]
    frames = []
    for path, visits in zip(paths, layers, strict=True):
        raw = _payload(epoch, rank, path, visits)
        frames.append(encode_frame(raw))
    extra = {}
    if columns and sum(len(r['data']) for r in frames) > WIRE_PER_WORKER:
        require(all(visits and all('edges' in visit for visit in visits) for visits in layers),
                'EP_PAGE_SCOPE')
        extra['column_pages'] = partition(frames)
    bounds(frames, **extra)
    return dict(records=records, frames=frames, **extra)


def bounds(frames, *, column_pages=None):
    require(all(type(r['data']) is str and _natural(r['size']) and
            0 < r['size'] <= RAW_PER_LAYER for r in frames)
            and sum(r['size'] for r in frames) <= RAW_PER_WORKER, 'EP_LAYER_BUDGET')
    if column_pages is None:
        require(sum(len(r['data']) for r in frames) <= WIRE_PER_WORKER, 'EP_LAYER_BUDGET')
    else:
        require(type(column_pages) is list and len(column_pages)>1
                and all(type(i) is int for i in column_pages)
                and column_pages == partition(frames), 'EP_PAGE_ORDER')


def decode_frame(receipt):
    require(_natural(receipt['size']) and 0 < receipt['size'] <= RAW_PER_LAYER
            and type(receipt['data']) is str and len(receipt['data']) <= WIRE_PER_WORKER,
            'EP_LAYER_BUDGET')
    try:
        src = base64.b64decode(receipt['data'], validate=True)
        decoder = zlib.decompressobj()
        raw = decoder.decompress(src, receipt['size'] + 1)
    except (ValueError, zlib.error) as exc:
        raise ValueError('EP_LAYER_COMPRESSION') from exc
    require(decoder.eof and not decoder.unconsumed_tail and not decoder.unused_data
            and len(raw) == receipt['size'] and hashlib.sha256(raw).hexdigest() == receipt['sha256'],
            'EP_LAYER_BYTES')
    return raw


def decode_layers(report, rank, paths):
    frames = report['frames']
    bounds(frames, column_pages=report.get('column_pages'))
    require(len(frames) == len(paths) > 0 and
            len(report['records']) == report['steps'] == report['completed_steps'] <= STEP_LIMIT,
            'EP_LAYER_COMPLETION')
    out = []
    for path, receipt in zip(paths, frames, strict=True):
        raw = decode_frame(receipt)
        epoch, contributor, target, visits = json.loads(raw)
        require(epoch == report['epoch'] and contributor == rank and target == path and
                len(visits) == report['steps'], 'EP_LAYER_BINDING')
        if 'column_pages' in report:
            require(visits and all('edges' in visit for visit in visits), 'EP_PAGE_SCOPE')
        out.append(visits)
    for i, rows in enumerate(zip(*out, strict=True), 1):
        require(step_digest(report['epoch'], rank, paths, rows, i) == report['records'][i-1],
                'EP_LAYER_SEQUENCE')
    return out


def layer_packets(reports, placement, group, *, k, epoch, mode, paths, columns=None, review_edges=None):
    """Reconcile each layer against the original team and dispatch order."""
    from collections import Counter
    from .environment import fingerprint
    from .service_expert_join import packets

    require(len(reports) == len(group) == (2 if columns is None else len(columns.members))
            and len(paths) == len(set(paths)) > 1,
            'EP_STACK_MEMBERS')
    require(all(r['pending_join'] is True and r['epoch'] == epoch and not r['first_failure']
                and not r['open_step'] and not r['recovery_required'] and r['paths'] == list(paths)
                and r['steps'] == reports[0]['steps'] for r in reports), 'EP_STACK_SEQUENCE')
    if any('column_pages' in r for r in reports):
        require(columns is not None and len(group)==4 and review_edges is not None, 'EP_PAGE_SCOPE')
    decoded = [decode_layers(r, rank, paths) for r, rank in zip(reports, group, strict=True)]
    summaries = [{} for _ in reports]
    edge_proofs = {}
    for layer, (path, sides) in enumerate(zip(paths, zip(*decoded, strict=True), strict=True)):
        if review_edges is not None:
            checks = review_edges(layer, path, sides)
            edge_proofs[path] = dict(steps=len(checks), digest=fingerprint(checks),
                    endpoints=sorted({x['endpoint'] for x in checks}),
                    sampled={key:sum(x[key] for x in checks)
                             for key in ('dp_sum_words','tp_sum_words','shared_add_words')})
        else:
            require(not any('edges' in row for visits in sides for row in visits), 'EP_STACK_UNCHECKED')
        selected = [dict(report, records=visits) for report, visits in zip(reports, sides, strict=True)]
        observed = packets(selected, placement, group, k=k, epoch=epoch, mode=mode, columns=columns)
        for dst, proof in zip(summaries, observed, strict=True):
            dst[path] = {key:proof[key] for key in (
                'attempts','readers','active_pairs','per_engine','from_peer','remote_to_idle',
                'nonbusiness_exceptions','active_steps','experts_seen','orders_sha256',
                'changed','adjacent','dispatch_steps')}
    result = []
    for report, by_path in zip(reports, summaries, strict=True):
        def total(key):
            return sum(item[key] for item in by_path.values())

        def counts(key):
            combined = Counter()
            for item in by_path.values():
                combined.update(item[key])
            return dict(combined)

        seen = sorted({expert for item in by_path.values() for expert in item['experts_seen']})
        result.append(dict(report, pending_join=False, by_path=by_path,
            attempts=counts('attempts'), readers=total('readers'), active_pairs=total('active_pairs'),
            per_engine=counts('per_engine'), from_peer=total('from_peer'),
            remote_to_idle=total('remote_to_idle'), experts_seen=seen,
            nonbusiness_exceptions=counts('nonbusiness_exceptions'),
            orders_sha256=fingerprint([v['orders_sha256'] for v in by_path.values()]),
            changed=counts('changed'), adjacent=total('adjacent'), dispatch_steps=total('dispatch_steps'),
            **({'column_returns':edge_proofs} if review_edges is not None else {})))
    return result

PREFIX_SOURCE = 'applied.final.prefix.v1'


def check_prefix(before, final, rank, *, referenced):
    """Check the original raw layer digests using the final report of this rank.

    Compression is only a wire format. Never depend on a particular zlib
    stream, or reuse a query result from a different operation.
    """
    count = before['steps']
    paths = final['paths']
    require(all(before[k] == final[k] for k in (
        'epoch', 'ticket', 'paths', 'readers', 'active_pairs', 'changed',
        'per_engine', 'from_peer', 'remote_to_idle', 'adjacent', 'experts_seen',
        'dispatch_steps', 'pins')) and not before['first_failure'] and not final['first_failure']
        and _natural(count) and count == before['completed_steps'] == len(before['records'])
        and count <= final['steps'] and before['records'] == final['records'][:count]
        and len(before['frames']) == len(paths), 'EP_CLEAN_PREFIX')
    if referenced:
        require(before['frame_source'] == PREFIX_SOURCE and
                all(set(x) == {'size','sha256'} for x in before['frames']), 'EP_CLEAN_REFERENCE')
    else:
        require('frame_source' not in before and
                all(set(x) == {'size','sha256','data'} for x in before['frames']), 'EP_CLEAN_SOURCE')
        decode_layers(before, rank, paths)
    require('frame_source' not in final, 'EP_CLEAN_SOURCE')
    layers = decode_layers(final, rank, paths)
    for path, visits, receipt in zip(paths, layers, before['frames'], strict=True):
        raw = _payload(before['epoch'], rank, path, visits[:count])
        require(receipt['size'] == len(raw) and receipt['sha256'] == hashlib.sha256(raw).hexdigest()
                and all(item['frame']['dummy'] is True for item in visits[count:]), 'EP_CLEAN_LAYER')


def reference_clean(evidence, *, members=None):
    """Copy the response without duplicating the verified data in its prefix."""
    prepared = []
    ranks = set()
    for row, end in zip(evidence['prepared_workers'], evidence['applied'], strict=True):
        rank = row['rank']
        require(rank not in ranks and all(row[k] == end[k] for k in ('rank', 'boot', 'engine'))
                and row['run'] == end['service'] and row['ok'] and end['ok'] and end['binding'] is None
                and list(row['binding']) == [end['service'], end['owner'], end['generation'], end['name']],
                'EP_CLEAN_IDENTITY')
        ranks.add(rank)
        report = row['report']
        check_prefix(report, end['final'], rank, referenced=False)
        refs = [dict(size=x['size'], sha256=x['sha256']) for x in report['frames']]
        prepared.append(dict(row, report=dict(report, frames=refs, frame_source=PREFIX_SOURCE)))
    if members is None:
        require(len(ranks) == 2, 'EP_STACK_MEMBERS')
    else:
        require(len(set(members)) == len(members) == 4 and
                tuple(x['rank'] for x in prepared) == tuple(members), 'EP_STACK_MEMBERS')
    return dict(evidence, prepared_workers=prepared)
