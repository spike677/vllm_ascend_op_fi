"""Bounded lossless receipts for a stack of AllGather readers.

The step number belongs to the scheduler. A step can visit multiple
independent expert modules. Retain the signed inverse only for sampled visits.
Only metadata is serialized. No tensors, token IDs or weight data.
"""
import base64
import hashlib
import json
import zlib

from .service_projection import require
from .service_expert_join import SAMPLE_STEPS as STEP_LIMIT, sample_count
from .service_expert_pages import PAGE_BYTES, partition


# A single page remains the default. Column dispatch and named route
# receipts can carry an ordered page index. Raw limits still apply per
# layer and per worker. Never split a layer or read from another query.
WIRE_PER_WORKER = PAGE_BYTES
RAW_PER_LAYER = 2 * 1024 * 1024
RAW_PER_WORKER = 48 * 1024 * 1024


def _natural(value):
    return type(value) is int and value >= 0


def _payload(epoch, rank, paths, rows):
    return json.dumps([epoch, rank, paths, rows], sort_keys=True,
                      allow_nan=False, separators=(',', ':')).encode()


def _check_step(paths, rows, step):
    require(_natural(step) and 0 < step and len(paths) == len(set(paths)) == len(rows)
            and paths and all(type(k) is str and k for k in paths), 'EP_LAYER_SET')
    first = rows[0]
    if 'schedule' in first and 'frame' not in first:
        # Scores and dispatch can differ by layer. The scheduler and source
        # positions, including padding/dummy exclusions, cannot.
        keys=('schedule','extent','valid_by_engine','active','returned','runner_extent')
        require(all(rec['step']==step and rec['path']==path and rec['layer']==i and
                    'frame' not in rec and all(rec.get(k)==first.get(k) for k in keys)
                    for i,(path,rec) in enumerate(zip(paths,rows,strict=True))), 'EP_ROUTE_LAYER_BATCH')
        return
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


def _route_visits(epoch, rank, path, visits):
    from .service_catalogue import OVERFLOW_NAME, ROUTING_NAME
    require(visits and all(row.get('name') in (OVERFLOW_NAME, ROUTING_NAME)
            and row['name']==visits[0]['name'] and row.get('rank')==rank
            and row.get('operation')==epoch and row.get('path')==path
            and 'schedule' in row and 'frame' not in row and 'edges' not in row
            for row in visits), 'EP_ROUTE_PAGE_SCOPE')


def encode_layers(epoch, rank, paths, layers, *, columns=False, routes=False):
    """Use one compression stream per module. A late dummy only extends step hashes."""
    require(0 < len(paths) == len(layers) and len(layers[0]) <= STEP_LIMIT, 'EP_LAYER_COUNT')
    # A retained window has its own origin. Never reset the scheduler sequence.
    start = layers[0][0]['step'] if layers[0] else 1
    records = [step_digest(epoch, rank, paths, rows, i)
               for i, rows in enumerate(zip(*layers, strict=True), start)]
    frames = []
    for path, visits in zip(paths, layers, strict=True):
        raw = _payload(epoch, rank, path, visits)
        frames.append(encode_frame(raw))
    extra = {}
    require(not (columns and routes), 'EP_PAGE_SCOPE')
    if routes and sum(len(r['data']) for r in frames) > WIRE_PER_WORKER:
        for path, visits in zip(paths,layers,strict=True):
            _route_visits(epoch,rank,path,visits)
        extra['route_pages'] = partition(frames)
    elif columns and sum(len(r['data']) for r in frames) > WIRE_PER_WORKER:
        require(all(visits and all('edges' in visit for visit in visits) for visits in layers),
                'EP_PAGE_SCOPE')
        extra['column_pages'] = partition(frames)
    bounds(frames, **extra)
    if start != 1:
        extra['first_step'] = start
    return dict(records=records, frames=frames, **extra)


def bounds(frames, *, column_pages=None, route_pages=None):
    require(all(type(r['data']) is str and _natural(r['size']) and
            0 < r['size'] <= RAW_PER_LAYER for r in frames)
            and sum(r['size'] for r in frames) <= RAW_PER_WORKER, 'EP_LAYER_BUDGET')
    require(column_pages is None or route_pages is None, 'EP_PAGE_SCOPE')
    pages=column_pages if route_pages is None else route_pages
    if pages is None:
        require(sum(len(r['data']) for r in frames) <= WIRE_PER_WORKER, 'EP_LAYER_BUDGET')
    else:
        require(type(pages) is list and len(pages)>1
                and all(type(i) is int for i in pages)
                and pages == partition(frames), 'EP_PAGE_ORDER')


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
    require(not ('route_pages' in report and 'column_pages' in report)
            and all(type(report[k]) is list for k in ('route_pages','column_pages') if k in report),
            'EP_PAGE_SCOPE')
    bounds(frames, column_pages=report.get('column_pages'), route_pages=report.get('route_pages'))
    start = report.get('first_step', 1)
    # A suffix can be decoded for diagnostics but never joined as a full run.
    count = sample_count(report) if start == 1 else len(report['records'])
    require(len(frames) == len(paths) > 0 and _natural(start) and start>0 and
            report['steps']==report['completed_steps'] and len(report['records'])==count<=STEP_LIMIT and
            (start==1 or count>0 and start+count-1==report['steps']),
            'EP_LAYER_COMPLETION')
    out = []
    for path, receipt in zip(paths, frames, strict=True):
        raw = decode_frame(receipt)
        epoch, contributor, target, visits = json.loads(raw)
        require(epoch == report['epoch'] and contributor == rank and target == path and
                len(visits) == count, 'EP_LAYER_BINDING')
        if 'column_pages' in report:
            require(visits and all('edges' in visit for visit in visits), 'EP_PAGE_SCOPE')
        if 'route_pages' in report:
            _route_visits(epoch,rank,path,visits)
            require(not out or out[0][0]['name']==visits[0]['name'],'EP_ROUTE_PAGE_SCOPE')
        out.append(visits)
    for i, rows in enumerate(zip(*out, strict=True), 1):
        require(step_digest(report['epoch'], rank, paths, rows, start+i-1) == report['records'][i-1],
                'EP_LAYER_SEQUENCE')
    return out


def sampled(stream, visits):
    """Recompute only a detail prefix. Never change counters for completed work."""
    from .environment import fingerprint
    digest=''
    for i,visit in enumerate(visits,1):
        require(visit['step']==i,'EP_STREAM_SAMPLE_STEP')
        digest=fingerprint([digest,visit])
    return dict(stream,retained=len(visits),samples=digest)


def bounded_layers(session, report):
    """On payload exhaustion, keep the last published prefix for this generation."""
    def encode():
        return encode_layers(session.epoch,session.inv.identity['rank'],session.paths,
                             session.tracks,columns=getattr(session,'column_packets',False),
                             routes=getattr(session,'route_receipts',False))
    try:
        encoded=encode()
    except ValueError as exc:
        # Reject corrupt or mismatched receipts. Only size limits are optional.
        if str(exc) not in ('EP_LAYER_RAW','EP_LAYER_BUDGET','EP_PAGE_DATA','EP_PAGE_BUDGET'):
            raise
        previous=getattr(session,'published',0)
        require(previous<len(session.tracks[0]),'EP_LAYER_MINIMUM')
        for visits,ledger in zip(session.tracks,session.streams,strict=True):
            require(len(visits)==ledger.state['retained'],'EP_STREAM_LENGTH')
            del visits[previous:]
            ledger.detail=False
            ledger.state=sampled(ledger.state,visits)
        session.sample_limit=str(exc)
        report.update(session.stream_report())
        encoded=encode()
    session.published=len(encoded['records'])
    report.update(encoded)
    if hasattr(session,'sample_limit'):
        report['detail_limit']=session.sample_limit


def layer_prefix(reports,group,epoch,paths,*,width,paged,routes=False):
    """Decode the common verified prefix without replacing full stream counters."""
    require(len(reports) == len(group) == width
            and len(paths) == len(set(paths)) > 1,
            'EP_STACK_MEMBERS')
    require(all(r['pending_join'] is True and r['epoch'] == epoch and not r['first_failure']
                and not r['open_step'] and not r['recovery_required'] and r['paths'] == list(paths)
                and r['steps'] == reports[0]['steps'] for r in reports), 'EP_STACK_SEQUENCE')
    if any('column_pages' in r for r in reports):
        require(len(group)==4 and paged and not routes, 'EP_PAGE_SCOPE')
    if any('route_pages' in r for r in reports):
        require(routes and not paged, 'EP_ROUTE_PAGE_SCOPE')
    decoded = [decode_layers(r, rank, paths) for r, rank in zip(reports, group, strict=True)]
    for report in reports:
        require(report.get('first_step',1)==1,'EP_STACK_PREFIX')
        if 'stream' in report:
            streams=report['stream']
            require(len(streams)==len(paths) and len({s['schedule'] for s in streams})==1,
                    'EP_STACK_STREAM')
    # A byte limit can be reached on only one owner. Preserve all original
    # receipts, but replay only the prefix present on every member.
    lengths=[len(r['records']) for r in reports]
    common=min(lengths)
    if common!=max(lengths):
        require(all('stream' in r and (n==max(lengths) or r.get('detail_limit') in
                    ('EP_LAYER_RAW','EP_LAYER_BUDGET','EP_PAGE_DATA','EP_PAGE_BUDGET'))
                    for n,r in zip(lengths,reports,strict=True)),'EP_STACK_DETAIL_LENGTH')
        for report,tracks in zip(reports,decoded,strict=True):
            for stream,visits in zip(report['stream'],tracks,strict=True):
                require(sampled(stream,visits)==stream,'EP_STREAM_SAMPLE')
    return decoded,common


def layer_reports(reports,layer,sides,common):
    selected = [dict(report, records=visits) for report, visits in zip(reports, sides, strict=True)]
    for entry in selected:
        if 'stream' in entry:
            stream=entry['stream'][layer]
            entry['stream']=(sampled(stream,entry['records']) if stream['retained']>common else stream)
    return selected


def layer_packets(reports, placement, group, *, k, epoch, mode, paths, columns=None, review_edges=None):
    """Reconcile each layer against the original team and dispatch order."""
    from collections import Counter
    from .environment import fingerprint
    from .service_expert_join import packets

    decoded,common=layer_prefix(reports,group,epoch,paths,
                                width=2 if columns is None else len(columns.members),
                                paged=columns is not None and review_edges is not None)
    summaries = [{} for _ in reports]
    edge_proofs = {}
    for layer, (path, sides) in enumerate(zip(paths, zip(*decoded, strict=True), strict=True)):
        sides=[side[:common] for side in sides]
        if review_edges is not None:
            checks = review_edges(layer, path, sides)
            edge_proofs[path] = dict(steps=len(checks), digest=fingerprint(checks),
                    endpoints=sorted({x['endpoint'] for x in checks}),
                    sampled={key:sum(x[key] for x in checks)
                             for key in ('dp_sum_words','tp_sum_words','shared_add_words')})
        else:
            require(not any('edges' in row for visits in sides for row in visits), 'EP_STACK_UNCHECKED')
        selected=layer_reports(reports,layer,sides,common)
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
            retained_steps=len(report['records']),replayed_steps=common,sample_complete=report['steps']==common,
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
    count = sample_count(before)
    if 'stream' in before or 'stream' in final:
        require(len(before['stream'])==len(final['stream'])==len(final['paths']) and
                all(a['completed']<=b['completed'] and a['last_business']==b['last_business']
                    and all(a[k]==b[k] for k in ('active_pairs','slots','tokens','hits','changed',
                        'dispatch_steps','remote_to_idle','from_peer','local_tokens'))
                    and (a['completed']!=b['completed'] or a==b)
                    for a,b in zip(before['stream'],final['stream'],strict=True)), 'EP_CLEAN_STREAM')
    paths = final['paths']
    require(all(before[k] == final[k] for k in (
        'epoch', 'ticket', 'paths', 'readers', 'active_pairs', 'changed',
        'per_engine', 'from_peer', 'remote_to_idle', 'adjacent', 'experts_seen',
        'dispatch_steps', 'pins')) and not before['first_failure'] and not final['first_failure']
        and _natural(count) and count==len(before['records']) and
        before['steps']==before['completed_steps']<=final['steps'] and count<=sample_count(final) and before['records'] == final['records'][:count]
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
