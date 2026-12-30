"""Q4 W8 persistent edits for the restart-only combined scope.

No hook, RPC, permission, recovery or load implementation lives here. The
caller owns the drained group. Physical readbacks are local evidence only.
Neither a successful stop nor a successful group check authorizes traffic.
"""
import sys
from copy import deepcopy

import torch
from dataclasses import replace

from . import service_combined_scales as combined
from .environment import fingerprint
from .service_expert_exchange import _digest
from .service_expert_scale_write import SCALE_NAME
from .service_persistent_write import linear_target, inspect_allocation, Offset
from .service_persistent_spec import persistent_spec
from .service_expert_code_write import CODE_BLOCK_BYTES, write_linear_codes
from .service_projection import PROJECTIONS, require
from .service_projection_binding import layout, stamp
from .service_profiles import Q4
from .service_qsa_prebound import verify_layout
from .service_qsa_replicas import verify_copies
from .service_reload_evidence import bytes_of


def restart_policy():
    from .service_persistent_spec import RESTART_POLICY
    return RESTART_POLICY


def valid_extent(record, *, cpu, scale=None):
    """Scale copies must be dense ND. Codes are the audited QMM input format."""
    if not (type(record) is dict and type(record.get('nbytes')) is int and record['nbytes'] > 0
            and _digest(record.get('sha256'))):
        return False
    base = {'sha256', 'nbytes', 'format'}
    if cpu:
        return set(record) == base and record['format'] == 'cpu'
    width = {None: 1, 'bfloat16': 2, 'float32': 4}.get(scale)
    return (width is not None and set(record) == base | {
                'backing_bytes', 'storage_units', 'element_bytes', 'packed_nz_int32'}
            and all(type(record[k]) is int for k in
                    ('format', 'backing_bytes', 'storage_units', 'element_bytes'))
            and record['element_bytes'] == width and record['packed_nz_int32'] is False
            and record['storage_units'] * width == record['backing_bytes'] == record['nbytes']
            and record['format'] == (Q4.storage_format if scale is None else 2))


def check_device(q, device):
    if device.type == 'cpu':
        require(q.identity['hardware'] == 'cpu', 'LINEAR_RESTART_DEVICE')
        return
    require(device.type == 'npu' and q.ops is sys.modules.get('torch_npu')
            and device.index == torch.npu.current_device()
            and q.identity['hardware'] == torch.npu.get_device_name(device.index) != 'cpu'
            and all(callable(getattr(q.ops, attr, None)) for attr in
                    ('get_storage_size', 'get_npu_format', 'npu_quant_matmul', 'npu_dynamic_quant')),
            'LINEAR_RESTART_DEVICE')


def _summary(values, indices):
    subset = {k: v for k, v in values.items() if k.rsplit('.', 1)[0] in indices}
    return dict(count=len(values), bytes=sum(v['nbytes'] for v in values.values()),
                sha256=fingerprint(values), index_sha256=fingerprint(subset))


def verify_group(receipts, *, owners, identities, rows, census, key, operation,
                 phase='prepared', prepared=None, stop_operation=None):
    """Check ordered real TP columns and complete index copies under a common scope.

    This compares commitments. It neither creates a new permission nor verifies
    the W4 commit, actual readers, cache disposal, or the replacement instance.
    """
    policy = restart_policy()
    require(rows and len(key) == 4 and key[3] == rows[0]['name'], 'LINEAR_RESTART_GROUP')
    spec = persistent_spec(key[3])
    weight = spec.mode == 'weight'
    scope = combined.preflight(rows, owners, identities, spec.name, census=census, policy=policy)
    require(phase in ('prepared', 'applied', 'stopped') and len(receipts) == len(owners.members)
            and len(key) == 4 and key[0] == owners.service and key[3] == spec.name
            and type(key[1]) is str and key[1] and type(key[2]) is int and key[2] > 0
            and type(operation) is str and operation, 'LINEAR_RESTART_GROUP')
    if phase == 'prepared':
        require(prepared is None, 'LINEAR_RESTART_PHASE')
    else:
        require(type(prepared) in (list, tuple), 'LINEAR_RESTART_PHASE')
        verify_group(prepared, owners=owners, identities=identities, rows=rows, census=census,
                     key=key, operation=operation)
    if phase == 'stopped':
        require(type(stop_operation) is str and stop_operation and operation != stop_operation,
                'LINEAR_RESTART_STOP')
    else:
        require(stop_operation is None, 'LINEAR_RESTART_PHASE')
    hidden = combined.declaration(spec.name)[1]['geometry']['hidden_size']
    cpu = identities[0]['hardware'] == 'cpu'
    require(all((identity['hardware'] == 'cpu') == cpu for identity in identities),
            'LINEAR_RESTART_DEVICE')
    for i, (r, row) in enumerate(zip(receipts, rows, strict=True)):
        require(r['phase'] == phase and type(r['rank']) is int and r['rank'] == row['rank']
                and r['boot'] == row['boot'] and r['binding'] == row['binding']
                and r['key'] == list(key) and type(r['key'][2]) is int and r['operation'] == operation
                and r['stop_operation'] == stop_operation and r['policy'] == policy
                and r['recovery_proven'] is r['release_allowed'] is r['restart_authorized'] is False
                and r['counts_as_online_clean'] is r['partial_write'] is False
                and r['restart_required'] is r['isolation_required'] is (phase != 'prepared')
                and r['stop_verified'] is (phase == 'stopped') and r['actual_consumption'] is None
                and type(r['written']) is type(r['attempted']) is int
                and r['preparation'] == fingerprint([row['binding'], key, operation, r['proposal']]),
                'LINEAR_RESTART_IDENTITY')
        p = r['proposal']
        if weight:
            _weight_commitment(p, row, cpu=cpu, hidden=hidden)
            _check_blocks(r, cpu=cpu)
        else:
            _scale_commitment(p, row, cpu=cpu, hidden=hidden)
        if prepared is not None:
            require(r['preparation'] == prepared[i]['preparation']
                    and r['readback'] == expected_readback(p, weight)
                    and r['written'] == r['attempted'] == len(p['target']), 'LINEAR_RESTART_READBACK')
        else:
            require(r['routed'] is r['readback'] is None and r['written'] == r['attempted'] == 0,
                    'LINEAR_RESTART_EARLY')
    indices = {item['index'] for item in rows[0]['qsa']['dispatch']['readers']}
    for field in ('codes', 'before', 'target'):
        verify_copies([dict(rank=r['rank'], boot=r['boot'], unmodified=_summary(r['proposal'][field], indices))
                       for r in receipts], owners)
    return dict(phase=phase, binding=scope['binding'], members=list(owners.members),
                policy=policy, group_digest=fingerprint(receipts), actual_consumption=None,
                recovery_proven=False, release_allowed=False, qualification_granted=False)


def expected_readback(proposal, weight):
    if weight:
        return dict(scales=proposal['codes'], codes=proposal['target'])
    return dict(scales=proposal['target'], codes=proposal['codes'])


def _weight_commitment(p, row, *, cpu, hidden):
    targets = set(row['fields'])
    protected = {k + '_scale' for k in targets}
    require(set(p) == {'before','codes','target','changed'}
            and set(p['before']) == set(p['target']) == set(p['changed']) == targets
            and protected <= p['codes'].keys() <= protected | {k + '_fp32' for k in protected},
            'LINEAR_RESTART_CODE_SCOPE')
    for k, layout_info in row['fields'].items():
        old, new, count = p['before'][k], p['target'][k], p['changed'][k]
        require(valid_extent(old, cpu=cpu) and valid_extent(new, cpu=cpu)
                and old['nbytes'] == new['nbytes'] == layout_info['bytes']
                and type(count) is int and 0 <= count <= old['nbytes']
                and (old['sha256'] != new['sha256']) == bool(count), 'LINEAR_RESTART_CODE_SCOPE')
    for k, digest in p['codes'].items():
        width, kind = (4, 'float32') if k.endswith('_fp32') else (2, 'bfloat16')
        field = k.removesuffix('_fp32').removesuffix('_scale')
        require(valid_extent(digest, cpu=cpu, scale=kind)
                and digest['nbytes'] * hidden == width * row['fields'][field]['bytes'],
                'LINEAR_RESTART_PROTECTED')


def _check_blocks(row, *, cpu):
    """A verified physical field can have zero writes when all codes saturate."""
    blocks, proposal = row.get('blocks'), row['proposal']
    if row['phase'] == 'prepared':
        require(blocks == {}, 'LINEAR_RESTART_CODE_EARLY')
        return
    require(type(blocks) is dict and blocks.keys() == proposal['target'].keys(),
            'LINEAR_RESTART_CODE_BLOCKS')
    for field, record in blocks.items():
        n = proposal['target'][field]['nbytes']
        w = record['written_blocks']
        require(set(record) == {'versions','written_blocks','unchanged_blocks','changed_codes'}
                and all(type(v) is int and v >= 0 for v in record.values())
                and record['versions'] == (w if cpu else 0)
                and w + record['unchanged_blocks'] == (n + CODE_BLOCK_BYTES - 1) // CODE_BLOCK_BYTES
                and w <= record['changed_codes'] == proposal['changed'][field] <= w * CODE_BLOCK_BYTES,
                'LINEAR_RESTART_CODE_BLOCKS')


def _scale_commitment(p, row, *, cpu, hidden):
    require(set(p) == {'before', 'target', 'codes'}
                and set(p['before']) == set(p['target']) == set(row['fields'])
                and set(p['codes']) == {s.rsplit('.', 1)[0] + '.weight' for s in p['target']}
                and all(valid_extent(v, cpu=cpu) for v in p['codes'].values())
                and all(valid_extent(v, cpu=cpu, scale=row['fields'][k]['encoding'])
                        for section in (p['before'], p['target']) for k, v in section.items())
                and all(p['before'][k]['nbytes'] == v['bytes'] == p['target'][k]['nbytes']
                        and p['before'][k]['sha256'] != p['target'][k]['sha256']
                        for k, v in row['fields'].items())
                and all(v['nbytes']*2 == hidden*row['fields'][k+'_scale']['bytes']
                        for k, v in p['codes'].items()),
                'LINEAR_RESTART_SCOPE')


def verify_stops(tx, ctx, operation, applied, stopped, routed_stops, *, prepared, owners,
                 identities, rows, census):
    """Audit both branches without changing the W4 transaction or reopening traffic.

    The physical W4 readback includes a binding of the *entire* inventory,
    including version counters on disjoint W8 scales. Keep both measurements:
    the original W4 ballot and all protected bytes must survive the W8 edit.
    """
    from dcatpfi_tools.service_ep_commit import ColumnCommit, attached_record
    require(type(tx) is ColumnCommit and tx.phase == 'attached' and tx.attachments
            and tx.digest == tx.group.digest and tx.groups == owners.tp
            and tx.members == tuple(zip(owners.members, owners.boots, strict=True))
            and tx.readbacks == fingerprint(tx.applied)
            and tx.attachments == fingerprint([attached_record(old, tx.readbacks) for old in tx.applied]),
            'LINEAR_RESTART_ROUTED_TRANSACTION')
    group = tx.group
    group.check_stop(ctx, operation)
    spec = persistent_spec(rows[0]['name'])
    require(group.name == spec.routed_name and group.reconcile(tx.applied, phase='applied')['ballot'] == tx.ready,
            'LINEAR_RESTART_ROUTED_BALLOT')
    require(all(binding[2] == stamp(identity) and binding[4] == row['projection_inventory']['binding']
                for binding, identity, row in zip(group.bindings, identities, rows, strict=True)),
            'LINEAR_RESTART_ROUTED_INVENTORY')
    args = dict(owners=owners, identities=identities, rows=rows, census=census, prepared=prepared,
                key=[*group.restart_key[:3], spec.name], operation=group.operation)
    verify_group(applied, phase='applied', **args)
    result = verify_group(stopped, phase='stopped', stop_operation=operation, **args)
    joint = []
    for old, proposed, terminal in zip(tx.applied, applied, stopped, strict=True):
        link = proposed['routed']
        require(proposed.get('blocks') == terminal.get('blocks'), 'LINEAR_RESTART_CODE_BLOCKS')
        require(link and link == terminal['routed'] and link['group'] == tx.digest
                and link['initial'] == tx.readbacks, 'LINEAR_RESTART_ROUTED_LINK')
        after = dict(old, applied_binding=link['binding'])
        require(fingerprint(after) == link['measured'], 'LINEAR_RESTART_ROUTED_MEASUREMENT')
        joint.append(after)
    proof = group.stopped(joint, routed_stops, ctx=ctx, operation=operation)
    require(proof['stop_proven'] is True and proof['traffic_released'] is False,
            'LINEAR_RESTART_ROUTED_STOP')
    return dict(result, routed=proof, initial=tx.readbacks, measured=fingerprint(joint),
                restart_required=True, isolation_required=True, counts_as_online_clean=False,
                restart_authorized=False, cache_recovery_proven=False)


class LinearScaleRestart:
    """One local W8 selection. Never retain original or target tensor copies."""

    def __init__(self, qsa, resident, receipt, *, policy):
        require(type(policy) is str and policy == restart_policy(), 'LINEAR_RESTART_EXPLICIT')
        self.linear, self.resident = qsa, resident
        self.receipt = deepcopy(receipt)
        self.spec = persistent_spec(receipt['name'])
        self.weight = self.spec.mode == 'weight'
        self.blocks = {}
        self.phase = 'new'
        self.attempted = self.written = 0
        self.readback = self.stop_operation = None
        self.routed = None

    def _bind(self, *, after_routed=False):
        q, row = self.linear, self.receipt
        if after_routed:
            # Resident.sites is intentionally idle-only. The existing live
            # owner and ballot now authenticate the routed half instead.
            digest, plan, _ = combined.declaration(self.spec.name)
            paths = combined._same_instance(q, self.resident.inventory, digest, plan)
            require(combined._site(q, self.spec.name) == row['qsa']
                    and combined._linear_fields(q.cache, paths, self.spec.name) == row['fields']
                    and combined._proof(row, q.identity, self.spec.name) == row['binding'],
                    'LINEAR_RESTART_BINDING')
        else:
            require(fingerprint(combined.capture(q, self.resident, self.spec.name)) == fingerprint(row),
                    'LINEAR_RESTART_BINDING')
        target = q.targets[self.spec.name]
        entries = {}
        for path, owners in target.scope.physical:
            (role, layer, split), = owners
            key = role, layer
            pin = q.cache.pins[key]
            require(split is None and role in ('qkv', 'qsa_index') and pin.path == path and key not in entries,
                    'LINEAR_RESTART_TARGET')
            fields = {label: t for label, t, _ in pin.pointers}
            require(set(fields) in ({'weight', 'weight_scale'}, {'weight', 'weight_scale', 'weight_scale_fp32'})
                    and len({t.device for t in fields.values()}) == 1, 'LINEAR_RESTART_FIELDS')
            check_device(q, fields['weight'].device)
            if fields['weight'].device.type != 'cpu':
                require(all(q.ops.get_npu_format(t) == 2 for label, t in fields.items() if label != 'weight'),
                        'LINEAR_RESTART_SCALE_FORMAT')
            w, scale = fields['weight'], fields['weight_scale']
            qsa_width = w.shape[1]
            verify_layout(pin.methods[0], (q.cache.geometry['hidden_size'], qsa_width), q.ops.get_npu_format)
            selected, suffix = (w, '.weight') if self.weight else (scale, '.weight_scale')
            require(selected.numel()*selected.element_size() == row['fields'][path+suffix]['bytes']
                    and ('weight_scale_fp32' not in fields or fields['weight_scale_fp32'].shape == scale.shape)
                    and len({desc[:2] for _, _, desc in pin.pointers}) == len(fields), 'LINEAR_RESTART_LAYOUT')
            entries[key] = pin
        require(entries and {p.path for p in entries.values()} ==
                {f.rsplit('.', 1)[0] for f in row['fields']}, 'LINEAR_RESTART_INCOMPLETE')
        return entries

    @staticmethod
    def _target(pin):
        obj = pin.methods[0]
        return linear_target(obj.weight_scale, getattr(obj, 'weight_scale_fp32', None),
                             gain=PROJECTIONS[SCALE_NAME].gain)

    def _read(self, *, propose=False):
        q = self.linear
        q.current(q.targets[self.spec.name].scope)
        codes, scales, targets, changed = {}, {}, {}, {}
        for key, pin in self.entries.items():
            require(q.cache.pins[key] is pin, 'LINEAR_RESTART_PIN')
            target = self._target(pin) if propose and not self.weight else None
            for label, t, _ in pin.pointers:
                name = pin.path + '.' + label
                if label == 'weight':
                    codes[name] = bytes_of(t)
                    if propose and self.weight:
                        offset = Offset(self.spec.linear.bits, self.spec.linear.gain)
                        value = inspect_allocation(t, offset, maximum_bytes=t.untyped_storage().nbytes())
                        require(value.before == codes[name]['sha256'] and value.nbytes == codes[name]['nbytes'],
                                'LINEAR_RESTART_CODE_STORAGE')
                        targets[name] = dict(codes[name], sha256=value.target)
                        changed[name] = value.changed
                else:
                    scales[name] = bytes_of(t)
                    if propose and not self.weight:
                        targets[name] = bytes_of(target.to(t))
                        require(targets[name] != scales[name], 'LINEAR_RESTART_UNCHANGED')
        if propose:
            if self.weight:
                return dict(before=codes, codes=scales, target=targets, changed=changed)
            return dict(before=scales, codes=codes, target=targets)
        return dict(scales=scales, codes=codes)

    def prepare(self, *, key, operation):
        require(self.phase == 'new' and len(key) == 4 and key[0] == self.receipt['run']
                and key[3] == self.spec.name and type(key[1]) is str and key[1]
                and type(key[2]) is int and key[2] > 0 and type(operation) is str and operation,
                'LINEAR_RESTART_PREPARE')
        self.key, self.operation = tuple(key), operation
        self.entries = self._bind()
        self.device, = {t.device for pin in self.entries.values() for _,t,_ in pin.pointers}
        self.proposal = self._read(propose=True)
        self.preparation = fingerprint([self.receipt['binding'], self.key, operation, self.proposal])
        self.phase = 'prepared'
        result = self.status()
        self.ready = fingerprint(result)
        return result

    def status(self):
        dirty = bool(self.attempted) or self.resident.phase in ('applied','attached','uncertain','restart_pending')
        return dict(phase=self.phase, key=list(self.key), operation=self.operation,
                    stop_operation=self.stop_operation, policy=restart_policy(), binding=self.receipt['binding'],
                    rank=self.receipt['rank'], boot=self.receipt['boot'], preparation=self.preparation,
                    routed=deepcopy(self.routed),
                    proposal=deepcopy(self.proposal), readback=deepcopy(self.readback),
                    **({'blocks': deepcopy(self.blocks)} if self.weight else {}),
                    attempted=self.attempted, written=self.written, stop_verified=self.phase == 'stopped',
                    restart_required=dirty, isolation_required=dirty or self.phase == 'uncertain',
                    partial_write=self.phase == 'uncertain' and dirty,
                    actual_consumption=None, recovery_proven=False, counts_as_online_clean=False,
                    release_allowed=False, restart_authorized=False)

    def _apply(self, key, pin):
        cache = self.linear.cache
        require(cache.pins[key] is pin, 'LINEAR_RESTART_PIN')
        pin.check_live(cache.model, cache.prefix)
        target = None if self.weight else self._target(pin)
        revised = []
        for label, t, desc in pin.pointers:
            name = pin.path + '.' + label
            require(t.device == self.device and layout(t) == desc, 'LINEAR_RESTART_LAYOUT')
            if (label == 'weight') != self.weight:
                require(bytes_of(t) == self.proposal['codes'][name], 'LINEAR_RESTART_CODES')
            elif self.weight:
                before, expected = self.proposal['before'][name], self.proposal['target'][name]
                require(bytes_of(t) == before, 'LINEAR_RESTART_CHANGED')
                self.attempted += 1
                stats = write_linear_codes(t, Offset(self.spec.linear.bits, self.spec.linear.gain),
                                           before, expected, self.proposal['changed'][name])
                require(bytes_of(t) == expected, 'LINEAR_RESTART_COPY')
                self.blocks[name] = stats
                self.written += 1
                if desc[-1] is not None:
                    desc = (*desc[:-1], desc[-1]+stats['versions'])
            else:
                value = target.to(t)
                require(bytes_of(t) == self.proposal['before'][name]
                        and bytes_of(value) == self.proposal['target'][name], 'LINEAR_RESTART_CHANGED')
                self.attempted += 1
                t.copy_(value)
                require(bytes_of(t) == self.proposal['target'][name], 'LINEAR_RESTART_COPY')
                self.written += 1
                if desc[-1] is not None:
                    desc = (*desc[:-1], desc[-1]+1)
            require(layout(t) == desc, 'LINEAR_RESTART_VERSION')
            revised.append((label, t, desc))
        updated = replace(pin, pointers=tuple(revised))
        updated.check_live(cache.model, cache.prefix)
        cache.pins[key] = self.entries[key] = updated

    def _check_routed(self, routed):
        resident = self.resident
        require(resident.phase == 'applied' and resident.binding is None and resident.reader is not None
                and resident.reader.decision is None and resident.reader.inventory is resident.inventory
                and resident.records[self.spec.routed_name] == self.receipt['sites'][self.spec.routed_name],
                'LINEAR_RESTART_ROUTED_PHASE')
        resident.check()
        owner = resident.reader.owner
        require(owner.cache is self.linear.cache and owner.runner is self.linear.runner
                and owner.identity is self.linear.identity and owner.operation == self.operation
                and owner.rank == self.receipt['rank'] and owner.boot == self.receipt['boot']
                and owner.group == owner._review.digest
                and owner._review.restart_key == (*self.spec.routed_key(self.key), True), 'LINEAR_RESTART_ROUTED_OWNER')
        owner.confirm(routed)
        observed = owner.verify()
        require(fingerprint(observed) == owner.readback, 'LINEAR_RESTART_ROUTED_ORIGINAL')
        return owner, observed

    def install(self, prepared, *, owners, identities, rows, census, routed=None, joint=None):
        require(self.phase == 'prepared', 'LINEAR_RESTART_STATE')
        try:
            verify_group(prepared, owners=owners, identities=identities, rows=rows, census=census,
                         key=self.key, operation=self.operation)
            rank = self.receipt['rank']
            require(fingerprint(prepared[owners.members.index(rank)]) == self.ready, 'LINEAR_RESTART_LOCAL')
            if routed is not None:
                owner, old = self._check_routed(routed)
            current = self._bind(after_routed=routed is not None)
            require(current.keys() == self.entries.keys() and all(current[k] is p for k,p in self.entries.items())
                    and self._read(propose=True) == self.proposal, 'LINEAR_RESTART_STALE')
            if self.device.type != 'cpu' or routed is not None:
                # Standalone fixtures cannot become device writers. Check the live permit
                # again after the last potentially long pre-write physical readback.
                from .service_scale_plan import RestartScales
                require(type(joint) is RestartScales and joint.linear is self and routed is joint.routed
                        and routed is not None and joint.proposals is prepared
                        and joint.proposal_digest == fingerprint(prepared), 'LINEAR_RESTART_JOINT')
                joint.check_grant(self.resident, joint.ctx, self.spec.routed_name, self.operation, joint.grant)
            self.phase = 'applying'
            for key, pin in self.entries.items():
                self._apply(key, pin)
            if routed is not None:
                now = owner.verify()
                require(now == dict(old, applied_binding=now['applied_binding']),
                        'LINEAR_RESTART_ROUTED_DRIFT')
                self.routed = dict(initial=fingerprint(routed), group=owner.group,
                                   binding=now['applied_binding'], measured=fingerprint(now))
            self.phase = 'applied'
            return self.verify()
        except BaseException:
            self.phase = 'uncertain' if self.attempted or self.resident.phase != 'idle' else 'rejected'
            raise

    def verify(self):
        require(self.phase == 'applied', 'LINEAR_RESTART_STATE')
        try:
            observed = self._read()
            require(self.preparation == fingerprint([self.receipt['binding'], self.key,
                                                     self.operation, self.proposal])
                    and observed == expected_readback(self.proposal, self.weight),
                    'LINEAR_RESTART_READBACK')
            self.readback = observed
            return self.status()
        except BaseException:
            self.phase = 'uncertain'
            raise

    def stop(self, *, key, operation, routed_stop=None):
        require(self.phase == 'applied' and tuple(key) == self.key and type(operation) is str
                and operation and operation != self.operation, 'LINEAR_RESTART_STOP')
        self.verify()
        try:
            if self.routed is not None:
                r = self.resident
                require(r.phase == 'restart_pending' and r.binding is None and r.reader is not None
                        and r.reader.owner.phase == 'restart_pending' and r.reader.owner.group == self.routed['group']
                        and r.reader.owner._review.restart_key == (*self.spec.routed_key(self.key), True)
                        and routed_stop and routed_stop['rank'] == self.receipt['rank']
                        and routed_stop['boot'] == self.receipt['boot'] and routed_stop['operation'] == operation
                        and routed_stop['enable'] == self.operation and routed_stop['group'] == self.routed['group']
                        and routed_stop['readback'] == self.routed['measured']
                        and routed_stop['restart_required'] is routed_stop['synchronized'] is True
                        and routed_stop['hooks'] == 0
                        and routed_stop['release_allowed'] is routed_stop['recovery_proven'] is False,
                        'LINEAR_RESTART_ROUTED_STOP')
            else:
                require(self.resident.phase == 'idle' and routed_stop is None, 'LINEAR_RESTART_ROUTED_PHASE')
        except BaseException:
            self.phase = 'uncertain'
            raise
        self.phase = 'stopped'
        self.stop_operation = operation
        return self.status()
