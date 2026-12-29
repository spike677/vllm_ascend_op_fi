"""Join read-only replay observations. Never make a write permit from them."""
from dataclasses import asdict

from fault_injection.b3.environment import fingerprint
from fault_injection.b3.service_v41_v2_rows import Step
from .service_replicas import natural, require, verify_identity


def _row_key(axis):
    # Execution may change on a peer-only replay. First SWA may use another
    # history floor. Neither may silently change the local source rows.
    return fingerprint(dict(spans=[asdict(s) for s in axis.spans],
                            rows=axis.source_rows, positions=axis.positions))


def _owners(axis):
    count = len(axis.source_rows)
    require(natural(axis.capacity) and 0 < count == len(axis.positions) <= axis.capacity
            and all(natural(r) for r in axis.source_rows)
            and all(a < b for a, b in zip(axis.source_rows, axis.source_rows[1:])),
            'REPLAY_AXIS')
    result = [None] * count
    stop = 0
    for span in axis.spans:
        require(type(span.sequence) is str and span.sequence and natural(span.start)
                and natural(span.stop) and stop <= span.start < span.stop <= count,
                'REPLAY_SPANS')
        stop = span.stop
        result[span.start:stop] = [span.sequence] * (stop-span.start)
    return result


def _mapping(step):
    base, short, first = step.original, step.replay, step.first_swa
    original = _owners(base)
    actual = _owners(short)
    require(base.source_rows == tuple(range(len(original))) and base.floor is None,
            'REPLAY_ORIGINAL')
    if step.mode == 'local':
        require(len(actual) == short.capacity and len(actual) < len(original)
                and short.floor and all(natural(v) for v in short.floor), 'REPLAY_LOCAL')
        for pos, source in enumerate(short.source_rows):
            require(source < len(original) and original[source] == actual[pos]
                    and short.positions[pos] == base.positions[source], 'REPLAY_SOURCE_ROW')
        if first is not None:
            require(first.source_rows == short.source_rows and first.spans == short.spans
                    and first.positions == short.positions and first.execution == short.execution
                    and first.capacity == short.capacity and first.floor
                    and len(first.floor)==len(short.floor)
                    and all(natural(x) and x<=y for x,y in zip(first.floor,short.floor)),
                    'REPLAY_FIRST_SOURCE')
    else:
        require(step.mode in ('original','peer_only') and first is None and short.floor is None
                and base.capacity == short.capacity and _row_key(base)==_row_key(short),
                'REPLAY_PEER_ROWS')


def _summary(axis):
    # Commit separately to the business-row map and to the history floor.
    # No request names or slot/position arrays leave the Worker.
    data = dict(valid=axis.valid(), physical=axis.capacity, execution=list(axis.execution),
                rows_sha256=_row_key(axis),
                floor_sha256=None if axis.floor is None else fingerprint(axis.floor))
    return dict(data, digest=fingerprint(data))


def _check_summary(axis):
    require(type(axis) is dict and set(axis)=={
        'valid', 'physical', 'execution', 'rows_sha256', 'floor_sha256', 'digest'
    }, 'REPLAY_SCHEMA')
    require(natural(axis['valid']) and natural(axis['physical']) and axis['physical']>0
            and axis['valid']<=axis['physical'] and type(axis['execution']) is list
            and len(axis['execution'])==2 and all(map(natural,axis['execution'])), 'REPLAY_COUNTS')
    for key in ('rows_sha256','floor_sha256'):
        value = axis[key]
        if key=='floor_sha256' and value is None:
            continue
        require(type(value) is str and len(value)==64 and
                all(c in '0123456789abcdef' for c in value), 'REPLAY_ROW_DIGEST')
    require(axis['digest']==fingerprint({k:v for k,v in axis.items() if k!='digest'}),
            'REPLAY_AXIS_DIGEST')


def receipt(identity, step, *, generation, ordinal):
    require(isinstance(step, Step) and natural(generation) and natural(ordinal),
            'REPLAY_WITNESS')
    _mapping(step)
    rep = identity['replica']
    return dict(schema=2, boot=identity['boot'], rank=identity['rank'], run=rep['run'],
                generation=generation, ordinal=ordinal, engine=rep['engine'],
                plan=[step.cut, step.start, step.end], mode=step.mode,
                original=_summary(step.original), replay=_summary(step.replay),
                first_swa=_summary(step.first_swa) if step.first_swa is not None else None)


def review(front, by_engine, package, records, *, generation, ordinal):
    """Join a single observed DP step, never by arrival order or local rank."""
    require(natural(front['api_count']) and natural(front['api_index'])
            and front['api_count'] == 1 and front['api_index'] == 0
            and front['profile'] == 'v41' and set(by_engine) == {0, 1}
            and all(len(group) == front['width'] for group in by_engine.values())
            and natural(generation) and natural(ordinal), 'REPLAY_FRONT')
    groups = verify_identity(front, by_engine, package)
    ids = {w['rank']:w['identity'] for members in by_engine.values() for w in members}
    require(all(type(row.get('schema')) is int and row['schema']==2
                and all(natural(row.get(k)) for k in ('rank','engine','generation','ordinal'))
                and type(row.get('plan')) is list and len(row['plan'])==3
                and all(map(natural,row['plan'])) for row in records), 'REPLAY_RECEIPT')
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
            require(fingerprint([row[k] for k in fields])==fingerprint([proof[k] for k in fields]),
                    'REPLAY_TP')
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
        _check_summary(base)
        _check_summary(short)
        require(base['floor_sha256'] is None, 'REPLAY_ORIGINAL_FLOOR')
        if mode == 'local':
            require(short['floor_sha256'] is not None, 'REPLAY_LOCAL_FLOOR')
            require(short['valid'] <= base['valid'] and short['physical'] < base['physical'],
                    'REPLAY_REDUCTION')
        else:
            require(short['valid'] == base['valid'] and short['physical'] == base['physical']
                    and short['floor_sha256'] is None and short['rows_sha256']==base['rows_sha256'],
                    'REPLAY_NO_LOCAL_CHANGE')
        cut, start, end = item['plan']
        require(0 <= cut <= start < end and start-cut in (0,1), 'REPLAY_RANGE')
        first = item['first_swa']
        if mode == 'local' and start == cut:
            _check_summary(first)
            require(first['floor_sha256'] is not None and all(first[k] == short[k] for k in
                    ('execution','valid','physical','rows_sha256')), 'REPLAY_FIRST_SWA')
        else:
            require(first is None, 'REPLAY_EXTRA_SWA')
    return dict(run=front['run'], generation=generation, ordinal=ordinal,
                groups=groups, engines=summary, control_enabled=False,
                operator_consumption_proven=False, qualification_granted=False)


class ReplayObserver:
    """Read a synchronized V2 context on a dedicated observation path.

    No automatic hook registration. Only a caller that already has the real
    replay context can emit an observation. A change of binding ends its use.
    """
    def __init__(self, worker, owner, body):
        from fault_injection.b3.service_v41_v2_rows import V2ReplayRows
        self.worker = worker
        self.identity = identity = worker._dcat_service_identity
        self.cache, error = worker._dcat_projection_cache
        self.links, issue = worker._dcat_projection_attention
        require(not error and not issue and self.links.cache is self.cache
                and self.cache.profile=='v41' and identity['profile']=='v41'
                and identity['runtime']['runner']=='v2' and identity['runtime']['dp']==2
                and identity['plugin'] is identity['measure'] is False, 'REPLAY_WORKER')
        self.reader = V2ReplayRows(owner, body)
        self.runner = worker.model_runner
        self.engine = identity['replica']['engine']
        self._current()
        config = self.cache.geometry
        require(self.reader.replicas==2 and self.reader.window==config['sliding_window']
                and self.reader.end==config['num_hidden_layers']
                and self.reader.cut==max(config['kv_source_layer_ids']), 'REPLAY_GEOMETRY')
        self.binding = self._pinned()

    def _current(self):
        w = self.worker
        require(w._dcat_service_identity is self.identity and w.model_runner is self.runner
                and w._dcat_projection_cache[0] is self.cache and w._dcat_projection_cache[1] is None
                and w._dcat_projection_attention[0] is self.links and w._dcat_projection_attention[1] is None
                and self.runner.model_state is self.reader.owner
                and self.runner.model.get_submodule(self.cache.prefix) is self.reader.body.layers
                and self.identity['replica']['engine']==self.engine, 'REPLAY_REPLACED')
        self.cache.check_generation(self.runner,self.identity,self.identity['boot'])

    def _pinned(self):
        data = self.cache.view(self.runner,self.identity,self.identity['boot'])
        links = self.links.view(self.runner,self.identity)
        require(not links['unresolved'] and not links['upstream_unresolved'], 'REPLAY_LINKS')
        return dict(manifest=data['manifest'],binding=data['binding'],links=links['links_sha256'])

    def observe(self, batch, *, original_execution, context, generation, ordinal):
        self._current()
        step = self.reader.observe(batch,dp_index=self.engine,original_execution=original_execution,
                                   context=context)
        item = receipt(self.identity,step,generation=generation,ordinal=ordinal)
        item['projection'] = dict(self.binding)
        return item

    def finish(self):
        self._current()
        require(self._pinned()==self.binding, 'REPLAY_BINDING_DRIFT')
        return dict(self.binding)


class QueryReplayReview:
    """Match row observations to one installed, ordered, read-only startup."""
    def __init__(self, startup, package):
        from .service_replicas import merge_views
        from fault_injection.b3.service_projection_plan import installed
        census = merge_views([startup])
        view = census.get('query_inventory')
        require(census['phase']=='startup' and census['api_count']==1 and view
                and view['complete'] is True and view['control_enabled'] is False,
                'REPLAY_STARTUP')
        self.front = startup['frontend']
        require(type(package) is str and len(package)==64
                and all(c in '0123456789abcdef' for c in package), 'REPLAY_PACKAGE')
        self.package = package
        self.by_engine = {0:[], 1:[]}
        self.pins = {}
        self.groups = census['tp']
        self.sources = view['index_sources']
        cfg = installed()[1]['models']['v41']['geometry']
        self.cut = max(cfg['kv_source_layer_ids'])
        self.end = cfg['num_hidden_layers']
        for identity, site in zip(startup['identity'],view['workers'],strict=True):
            rank = identity['rank']
            require(identity['runtime']['runner']=='v2' and identity['software']['sha256']==package
                    and site['rank']==rank and identity['boot']==site['boot'],'REPLAY_STARTUP_OWNER')
            self.by_engine[site['engine']].append(dict(identity=identity,rank=rank,boot=site['boot']))
            self.pins[rank] = dict(manifest=view['manifest'],binding=site['binding'],links=site['links'])
        self.closure = self._closure()

    def _closure(self):
        return fingerprint([self.front,self.by_engine,self.pins,self.groups,self.sources,
                            self.cut,self.end,self.package])

    def step(self, records, *, generation, ordinal):
        require(self._closure()==self.closure, 'REPLAY_ROSTER_DRIFT')
        result = review(self.front,self.by_engine,self.package,records,
                        generation=generation,ordinal=ordinal)
        require(result['groups']==self.groups and all(
            row.get('projection')==self.pins[row['rank']] for row in records),'REPLAY_PROJECTION')
        for data in result['engines'].values():
            cut,start,end = data['plan']
            require(cut==self.cut and end==self.end, 'REPLAY_CUT_LAYER')
            # Before the cut, the original input is still visible. At the
            # cut the complete KV write precedes any compressed first SWA.
            split = data['first_swa'] is not None
            no_replay = data['mode']=='original'
            boundary = end if no_replay else start
            segments = [dict(begin=0,stop=boundary,axis='original')]
            if split:
                segments.append(dict(begin=cut,stop=cut+1,axis='first_swa'))
            if not no_replay and start+int(split)<end:
                segments.append(dict(begin=start+int(split),stop=end,axis='replay'))
            data['query_axes'] = [s for s in segments if s['begin']<s['stop']]
            data['index_axes'] = {str(i):next(s['axis'] for s in segments
                                             if s['begin']<=i<s['stop']) for i in self.sources}
            # A peer-only switch can change the execution vector but does
            # not enter the separate full-batch KV writer on this engine.
            data['cut_kv_axis'] = 'original' if split or cut<boundary else 'replay'
            data['separate_full_kv_write_expected'] = split
        return dict(result, startup_closure=self.closure, activation_granted=False)
