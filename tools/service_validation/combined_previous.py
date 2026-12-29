"""Read-only, single-step checks for the adjacent-code operation.

Observe an existing ReaderStep after each producer and review it only after
the real readers close. No mutation, hooks, control actions or replay of an
operator. The expert side accepts one layer of actual AllGather records.
Matching source coordinates alone cannot attest a common service generation.
"""
from hashlib import sha256

import torch

from fault_injection.b3.environment import fingerprint
from fault_injection.b3.service_catalogue import CONTRACTS
from fault_injection.b3.service_expert_join import joined_step, roster, source_records, valid_rows
from fault_injection.b3.service_expert_ownership import natural
from fault_injection.b3.service_expert_packets import RoutedBatch
from fault_injection.b3.service_projection_events import require
from fault_injection.b3.service_projection_grouped import RoutedRows
from fault_injection.b3.service_projection_readers import ReaderStep
from fault_injection.b3.service_quant_roles import EDGES


def _contract(name):
    from fault_injection.b3.service_expert_binding import EP_PREVIOUS
    from fault_injection.b3.service_qsa_prebound import READERS
    require(name in EP_PREVIOUS and name in READERS and CONTRACTS[name].mode == 'previous'
            and EDGES['previous'].unit == 'borrowed_input', 'PREVIOUS_CONTRACT')
    return CONTRACTS[name]


class QsaStep:
    """Retain coordinates only, never the packet or a copy of its values."""

    def __init__(self, name, reader, *, rank, step, readers, axis):
        from fault_injection.b3.service_worker import RECIPES
        _contract(name)
        require(natural(rank) and natural(step) and step > 0
                and type(reader) is ReaderStep and reader.spec is RECIPES[name]
                and not reader.closed and not reader.consumed, 'PREVIOUS_READER')
        self.rank, self.step = rank, step
        self.reader = reader
        self.index = {p['qkv']: p['index'] for p in readers}
        self.paths = set(self.index).union(self.index.values())
        require(len(self.paths) == 2 * len(readers) and self.paths == set(reader.targets),
                'PREVIOUS_TARGETS')
        self.axis = {k: tuple(axis[k]) for k in ('counts','requests','slots')}
        slots = self.axis['slots']
        require(len(slots) == len(set(slots)) == len(self.axis['requests'])
                and all(map(natural,slots)), 'PREVIOUS_SLOTS')
        self.prefixes = {}
        self.shared = 0

    def produced(self, path):
        """Call once per existing producer, before either physical read."""
        reader = self.reader
        packet = reader.pending.get(path)
        require(packet is not None and not reader.closed and not reader.first_error
                and not self.prefixes.keys() & packet.pending.keys(), 'PREVIOUS_PACKET')
        paths = set(packet.pending)
        if len(paths) != 1:
            require(path in self.index and paths == {path, self.index[path]}
                    and all(reader.pending.get(p) is packet for p in paths), 'PREVIOUS_SHARED_EDGE')
            self.shared += 1
        end = 0
        requests, counts = [], []
        for span in packet.spans:
            require(span.start == end < span.stop, 'PREVIOUS_SPAN')
            end = span.stop
            requests.append(sha256(span.sequence.encode()).hexdigest())
            counts.append(end - span.start)
        require(tuple(counts) == self.axis['counts'] and tuple(requests) == self.axis['requests']
                and all(n >= end for n in packet.pending.values()), 'PREVIOUS_PREFIX')
        self.prefixes.update(packet.pending)

    def closed(self, frame):
        reader = self.reader
        require(all(self.axis[k] == tuple(frame[k]) for k in self.axis), 'PREVIOUS_AXIS')
        require(reader.closed and not reader.uncertain and not reader.first_error
                and not reader.pending and not reader.in_progress
                and reader.consumed == self.paths == self.prefixes.keys() == reader.readbacks.keys(),
                'PREVIOUS_OPEN_OR_FOREIGN_READ')
        end, pairs = 0, []
        for n in self.axis['counts']:
            end += n
            if n > 1:
                pairs.append((end-1,end-2))
        changes = {}
        for path, item in reader.readbacks.items():
            require(item['physical'] == self.prefixes[path] and item['valid'] == end
                    and item['members'] == len(self.axis['counts'])
                    and natural(item['changed']) and item['changed'] <= len(pairs), 'PREVIOUS_READBACK')
            changes[path] = item['changed']
        ev = reader.events
        require(ev['eligible_pairs'] == len(pairs) * len(self.paths)
                and ev['declared_reads'] == ev['readers'] == ev['intact_pairs'] == len(self.paths)
                and ev['producers'] == ev['closed_producers'] == len(self.paths)-self.shared
                and ev['borrowed_rows'] == ev['restored_rows'] == sum(changes.values()),
                'PREVIOUS_QSA_RESTORE')
        return dict(eligible=pairs, changed=changes, shared=self.shared)


def _routed(record, rank, placement, origins, spans, digest):
    """Reconstruct the same-expert predecessor even if its TopK slot moved."""
    ids = torch.tensor(record['ids'], device='cpu')
    slots = owners = pairs = ()
    if spans:
        rows = RoutedRows.from_dispatch(ids, ids, torch.tensor(record['expanded'], device='cpu'),
            torch.tensor(record['sizes'], device='cpu'), spans,
            experts=len(placement.physical_to_logical),
            local_start=placement.slots[placement.members.index(rank)][0], allocation=ids.numel())
        slots, owners = rows.indices, rows.owners
        pairs = RoutedBatch.from_rows(rows, spans, len(origins)).previous
    require(record['frame_hash'] == digest and record['slots'] == fingerprint(slots)
            and record['owners'] == fingerprint(owners) and record['previous'] == fingerprint(pairs)
            and record['adjacent'] == len(pairs), 'PREVIOUS_INVERSE')
    by_slot = dict(zip(slots, owners, strict=True))
    mapped = []
    for dest, source in pairs:
        row, choice, expert = by_slot[dest]
        prior, prior_choice, prior_expert = by_slot[source]
        require(row == prior+1 and expert == prior_expert, 'PREVIOUS_EXPERT')
        mapped.append(dict(origin=origins[row], expert=expert, slots=(dest,source),
                           choices=(choice,prior_choice)))
    reads = record['reads']
    require([r['role'] for r in reads] == ['w13','w2'], 'PREVIOUS_GMM')
    changes = {}
    for event in reads:
        role, delta = event['role'], event['changed']
        require(event['consumer_reads'] == 1 and event['source_intact'] is True
                and event['fused'] is (role == 'w13') and event['valid'] == len(slots)
                and event['skipped'] == ids.numel()-len(slots)
                and natural(delta) and event['eligible'] == len(pairs) >= delta == event['restored']
                and not (delta and 'private_code_bytes' in event), 'PREVIOUS_GMM_RESTORE')
        if role == 'w2' and delta:
            # The terminal GMM can clobber non-target bytes as well.
            size = event.get('restored_packet_bytes')
            require(natural(size) and size > 0 and size % ids.numel() == 0, 'PREVIOUS_TERMINAL')
        changes[role] = delta
    return dict(eligible=mapped, changed=changes)


def review_step(name, *, qsa, records, placement, group, step, k, columns=None):
    """Check one source step and one routed layer, never grant coverage."""
    spec = _contract(name)
    require(tuple(records) == tuple(group) and set(qsa) <= set(group)
            and natural(step) and step > 0 and natural(k) and k > 0, 'PREVIOUS_MEMBERS')
    ordered = [records[r] for r in group]
    joined_step(ordered, placement, group, step, k=k, columns=columns)
    sources, column, digests = source_records(ordered, group, columns)
    origins, spans = roster(sources, column, ordered[0]['extent'])
    main, experts, readers = {}, {}, set()
    for rank, row in records.items():
        frame = row['frame']
        if valid_rows(frame):
            require(isinstance(qsa.get(rank), QsaStep) and qsa[rank].rank == rank
                    and qsa[rank].step == step and qsa[rank].reader not in readers,
                    'PREVIOUS_MISSING_QSA')
            readers.add(qsa[rank].reader)
            main[rank] = qsa[rank].closed(frame)
        else:
            require(rank not in qsa, 'PREVIOUS_DUMMY_QSA')
        # A locally idle Worker can still read real rows from a remote engine.
        experts[rank] = _routed(row, rank, placement, origins, spans, digests[rank])
    missing = ['COMMON_GENERATION_AND_FINAL_AUDIT', 'EXACT_CHANGED_SLOTS']
    if columns is not None:
        missing.append('COLUMN_RETURN_REVIEW')
    return dict(name=name, version=spec.version, primitive=EDGES[spec.mode].operation,
                step=step, qsa=main, experts=experts, missing=missing,
                executable=False, qualification_granted=False)
