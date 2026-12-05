"""Serial pilot ingress and TP-consistent control; no catalogue generation."""
import asyncio
import hashlib
import json
import time
from .recipes import recipe


def checked(rows):
    if not isinstance(rows, list) or sorted(r.get('rank', -1) for r in rows) != [0, 1]:
        raise RuntimeError('B3_CONTROL_RANK_SET')
    return all(r.get('ok') is True for r in rows)


class PilotControl:
    def __init__(self, rpc, pause, resume):
        self.rpc, self.pause, self.resume = rpc, pause, resume
        self.lock = asyncio.Lock()
        self.active = None
        self.owner = None
        self.generation = 0
        self.quarantined = False
        self.owned_pause = False
        self.baselines = set()

    async def command(self, action, payload):
        async with self.lock:
            start = time.monotonic()
            if action not in ('enable', 'clean'):
                rows = await self.rpc(action, payload)
                return dict(exit_code=0 if checked(rows) else 4, ranks=rows,
                            elapsed_seconds=time.monotonic() - start)
            if self.quarantined:
                return dict(exit_code=5, code='B3_SERVICE_ISOLATED_RESTART_REQUIRED', recovery_required=True)
            if action == 'enable':
                if self.active is not None:
                    return dict(exit_code=4, code='B3_ALREADY_ENABLED', state_unchanged=True, service_healthy=True)
                try:
                    definition, digest = recipe(payload['name'])
                except (ValueError, KeyError) as exc:
                    return dict(exit_code=4, code=str(exc), state_unchanged=True, service_healthy=True)
                self.generation += 1
                owner = payload.get('owner', 'b3-pilot')
                request = dict(name=payload['name'], owner=owner, generation=self.generation)
            else:
                if self.active is None:
                    return dict(exit_code=4, code='B3_NOT_ENABLED', state_unchanged=True, service_healthy=True)
                definition, digest = self.active
                owner = self.owner
                request = dict(owner=owner, generation=self.generation)
            persistent = definition['kind'] in ('weight', 'kv')
            try:
                if persistent:
                    await self.pause()  # Refuses someone else's existing pause.
                    self.owned_pause = True
                rows = await self.rpc(action, request)
                good = checked(rows)
                if not good and action == 'enable':
                    rollback = await self.rpc('rollback_if_owner', request)
                    if not checked(rollback) or any(r['value'].get('recovery_required') for r in rollback):
                        raise RuntimeError('B3_PARTIAL_ENABLE_ROLLBACK_UNPROVEN')
                elif not good:
                    raise RuntimeError('B3_CLEAN_UNPROVEN')
                if self.owned_pause:
                    await self.resume()
                    self.owned_pause = False
                if good:
                    self.active, self.owner = ((definition, digest), owner) if action == 'enable' else (None, None)
                return dict(exit_code=0 if good else 4, ranks=rows,
                            elapsed_seconds=time.monotonic() - start,
                            service_healthy=True, scheduler_paused=False)
            except Exception as exc:
                self.quarantined = True
                # The API stops admitting traffic AND every reachable Worker
                # blocks its next execute_model. Keep an owned pause in place.
                try:
                    await self.rpc('quarantine', dict(reason=str(exc)))
                except Exception:
                    pass
                return dict(exit_code=5, code=str(exc), recovery_required=True,
                            scheduler_paused=self.owned_pause, next_action='restart_dedicated_service',
                            elapsed_seconds=time.monotonic() - start)

    def nonfinite(self, body, evidence, status, *, request_id, baseline_key):
        if not checked(evidence) or not checked(status):
            raise RuntimeError('B3_RESULT_EVIDENCE_INCOMPLETE')
        ranks = []
        for response in evidence:
            rank = response['rank']
            requests = response['value']['requests']
            selected = [steps for rid, steps in requests.items() if rid.startswith('cmpl-' + request_id)]
            if len(selected) != 1:
                raise RuntimeError('B3_RESULT_REQUEST_JOIN_UNPROVEN')
            steps = selected[0]
            row = dict(rank=rank, request_id=request_id,
                       **{k: sum(s[k] for s in steps) for k in ('nan', 'posinf', 'neginf')})
            row['evidence_sha256'] = hashlib.sha256(json.dumps(response, sort_keys=True).encode()).hexdigest()
            ranks.append(row)
        found = sum(r[k] for r in ranks for k in ('nan', 'posinf', 'neginf'))
        if not found:
            json.dumps(body, allow_nan=False)
            if self.active is None:
                self.baselines.add(baseline_key)
            return body
        if self.active is None or baseline_key not in self.baselines:
            raise RuntimeError('B3_NONFINITE_ATTRIBUTION_UNPROVEN')
        if any(not any(t['applied'] > 0 for t in r['value']['targets']) for r in status):
            raise RuntimeError('B3_NONFINITE_INJECTION_NOT_OBSERVED')
        return dict(object='dcatpfi.fault_result', status='NONFINITE_RESULT', request_id=request_id,
                    choices=[], fault=dict(code='INJECTED_NONFINITE_LOGITS', injection_attribution='PROVEN',
                    recipe_sha256=self.active[1], ranks=ranks))
