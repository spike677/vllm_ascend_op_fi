"""Bounded evidence from the real v1.1 control boundaries, without injection.

These are protocol observations, not externally supplied PASS records. In
particular an idle clean never claims recovery of modified model storage.
"""
import copy
import hashlib
import pathlib
import re

from .contract_observer import request_rows
from .environment import fingerprint
from .stack import binding_observation


class FoundationProtocol:
    def __init__(self, runtime, *, limit=512):
        self.runtime = runtime
        self.limit = limit
        self.events = []
        self.dropped = 0
        self.bound_nonces = set()
        from .foundation_binding import source_snapshot
        self.installed_sources, self.declared_functions = source_snapshot(runtime)
        self.originals = {name: binding_observation(obj, name) for obj, name in (
            (runtime.runner, 'execute_model'), (runtime.runner, 'sample_tokens'),
            (runtime.model, 'compute_logits'))}
        root = pathlib.Path(__file__).parent
        self.source = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                       for name in ('runtime.py', 'group.py', 'control_contract.py',
                                    'contract_runtime.py', 'foundation_protocol.py')}

    def append(self, kind, **details):
        if len(self.events) >= self.limit:
            self.dropped += 1
            return
        r = self.runtime
        self.events.append(dict(index=len(self.events), kind=kind, rank=r.rank,
            members=list(r.group.members), boot_id=r.boot_id, mode=r.mode,
            sequence=r.sequence, owner=r.owner, generation=r.generation,
            recipe_sha256=r.recipe_sha256, **copy.deepcopy(details)))

    def tensor_result(self, result):
        if result is None:
            return None
        return dict(shape=list(result.shape), dtype=str(result.dtype), device=str(result.device),
                    stride=list(result.stride()))

    def logits(self, result):
        rows = request_rows(self.runtime.runner)
        shape = self.tensor_result(result)
        joined = (shape is not None and len(shape['shape']) == 2 and rows['status'] == 'OBSERVED'
                  and shape['shape'][0] == len(rows['request_ids'])
                  and set(rows['request_ids']) == set(self.runtime.request_ids))
        self.append('logits_result', batch_rows=rows, result=shape, request_row_join=joined)

    def report(self):
        r = self.runtime
        r._identity_current()
        result = dict(schema='dcat.foundation-protocol-observation.v1', rank=r.rank,
            members=list(r.group.members), boot_id=r.boot_id,
            deployment_sha256=r.contract_store.identity, originals=self.originals,
            source_sha256=self.source, events=copy.deepcopy(self.events),
            installed_source_sha256=dict(self.installed_sources),
            complete=self.dropped == 0, dropped=self.dropped,
            runner_protocol=getattr(getattr(r, 'runner_adapter', None), 'kind', 'stored_batch'),
            runner_source_proof=getattr(getattr(r, 'runner_adapter', None), 'source_proof', None),
            method_identity_current=True, audit=r.audit(),
            contract_binding_granted=False, qualification_granted=False)
        result['sha256'] = fingerprint(result)
        return result


def emit(runtime, kind, **details):
    monitor = getattr(runtime, 'foundation_protocol', None)
    if monitor is not None:
        monitor.append(kind, **details)


def idle_clean(runtime, payload):
    """Exercise standard fence/clean/audit only when every rank owns nothing.

    The request carries a round ID, never ownership overrides or evidence. A
    peer with live resources makes every rank refuse before calling clean.
    """
    round_id = payload.get('round_id') if type(payload) is dict else None
    audit = runtime.audit()
    local_reason = None
    if (type(payload) is not dict or set(payload) != {'round_id'} or type(round_id) is not str
            or not re.fullmatch('[0-9a-f]{32}', round_id)):
        local_reason = 'FOUNDATION_CONTROL_ROUND_REQUIRED'
    elif runtime.in_step or audit['owner'] is not None or audit['recovery_required']:
        local_reason = 'FOUNDATION_IDLE_CLEAN_REQUIRES_IDLE'
    elif any(audit[k] for k in ('active_hooks', 'kv_leases', 'method_pins', 'snapshots',
                               'native_regions', 'hccl_state', 'hccl_buffer_bytes', 'pending')):
        local_reason = 'FOUNDATION_IDLE_CLEAN_HAS_RESOURCES'
    row = dict(rank=runtime.rank, members=list(runtime.group.members), round_id=round_id,
               reason=local_reason, audit=audit)
    rows = runtime.exchange(row)
    if (len(rows) != len(runtime.group.members) or {r.get('rank') for r in rows} != set(runtime.group.members)
            or any(r.get('members') != list(runtime.group.members) or r.get('round_id') != round_id
                   or r.get('reason') is not None for r in rows)):
        raise ValueError('FOUNDATION_IDLE_CLEAN_ALL_RANK_REFUSED')
    runtime._identity_current()
    before = runtime.audit()
    result = runtime.clean(None, runtime.generation)
    emit(runtime, 'idle_clean', round_id=round_id, before=before, after=runtime.audit(),
         standard_clean_restored=result['restored'], mutation_recovery_tested=False)
    return dict(rank=runtime.rank, standard_clean=result, audit=runtime.audit(),
                mutation_recovery_tested=False, qualification_granted=False)
