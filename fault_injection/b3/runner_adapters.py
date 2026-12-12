"""Runner protocol adapters, selected by interface facts and reviewed C37 source."""
import weakref
from .idle_control import idle, passthrough
from .readonly_v2_rows import field, request_rows as prepared_rows, unknown
from .stack import binding_observation

_ADAPTERS = weakref.WeakValueDictionary()


def require(value, reason):
    if not value:
        raise ValueError(reason)


def for_runner(runner):
    value = _ADAPTERS.get(id(runner))
    return value if value is not None and value.runner is runner else None


class RunnerAdapter:
    kind = 'stored_batch'

    def __init__(self, runtime, source_proof):
        self.runtime = runtime
        self.runner = runtime.runner
        self.source_proof = source_proof
        from .runner_source_contracts import live_identity
        self.entry_identity = live_identity(self.runner)

    def require_identity(self):
        from .runner_source_contracts import live_identity
        require(live_identity(self.runner) == self.entry_identity,
                'B3_RUNNER_FUNCTION_CHANGED_RESTART_REQUIRED')

    def bind(self):
        from .runner_control import bind_control
        bind_control(self.runtime, self)
        _ADAPTERS[id(self.runner)] = self

    def execute(self, original):
        return original

    def sample(self, wrapped):
        return wrapped

    def logits(self, wrapped, original):
        return wrapped

    def logits_ids(self, out):
        return list(getattr(getattr(self.runner, 'input_batch', None), 'req_ids', []))

    def observed_logits(self, out):
        return out

    def require_idle(self):
        return None


class PreparedBatchAdapter(RunnerAdapter):
    kind = 'prepared_batch'

    def __init__(self, runtime, source_proof):
        super().__init__(runtime, source_proof)
        self.scheduled = None
        self.prepared = None
        self.sampling = False
        self.sampler_call = False
        self.frame_sequence = None
        self.cached_rows = unknown()

    def rows(self):
        return self.cached_rows

    def require_idle(self):
        require(not self.sampling and self.prepared is None and self.scheduled is None
                and field(self.runner, 'execute_model_state') is None,
                'B3_RUNNER_NOT_DRAINED')

    def agree(self, reason, rows=None):
        if idle(self.runtime):
            if reason is not None:
                raise ValueError(reason)
            return True
        was_quarantined=self.runtime.quarantined
        try:return self._agree_strict(reason,rows)
        except ValueError as error:
            from .daily_recovery import defer
            if was_quarantined or not defer(self.runtime,error):raise
            self.runtime.quarantined=False
            return False

    def _agree_strict(self, reason, rows=None):
        r = self.runtime
        binding = dict(mode=r.mode, generation=r.generation if r.owner is not None else 0,
                       recipe_sha256=r.recipe_sha256 if r.owner is not None else None)
        # Slots are local addresses. Compare logical request rows across ranks;
        # validate each rank's slot inverse separately in validate_batch().
        logical_rows = ({key: rows[key] for key in ('request_ids', 'request_to_row', 'token_row_ranges')}
                        if rows is not None and rows.get('status') == 'OBSERVED' else rows)
        replies = r.exchange(dict(rank=r.rank, members=r.group.members, sequence=r.sequence,
            owner=r.owner, reason=reason, rows=logical_rows, **binding))
        replies = r._checked_step_replies(replies, binding)
        if any(x['reason'] is not None for x in replies) or any(x['rows'] != replies[0]['rows'] for x in replies):
            r.quarantined = True
            r.failure = r.failure or 'B3_RUNNER_ALL_RANK_REFUSED:' + str(next(
                (x['reason'] for x in replies if x['reason']), 'FRAME_ROW_MISMATCH'))
            raise ValueError(r.failure)

    def validate_batch(self, batch):
        rows = prepared_rows(self.runner, batch)
        require(rows['status'] == 'OBSERVED' and rows.get('token_row_status') == 'OBSERVED',
                'B3_PREPARED_ROWS_UNPROVEN')
        require(self.scheduled is not None and set(rows['request_ids']) == set(self.scheduled),
                'B3_SCHEDULER_ROW_MISMATCH')
        require(all(end-start == self.scheduled[rid]
                    for rid, (start, end) in rows['token_row_ranges'].items()),
                'B3_SCHEDULED_TOKEN_MISMATCH')
        require(self.frame_sequence == self.runtime.sequence, 'B3_FRAME_SEQUENCE_MISMATCH')
        return rows

    def bind(self):
        r = self.runtime
        original = self.runner.prepare_inputs
        def prepare(*args, **kwargs):
            if not r.in_step or self.scheduled is None:
                return original(*args, **kwargs)
            reason = None; rows = None; result = None; first = None
            try:
                result = original(*args, **kwargs)
                require(self.prepared is None, 'B3_DUPLICATE_PREPARE')
                rows = self.validate_batch(result)
            except Exception as error:
                first = error; reason = type(error).__name__ + ':' + str(error)
            try:
                self.agree(reason, rows)
            except ValueError as error:
                raise error from first
            if result is None and first is not None:raise first
            self.prepared = result
            self.cached_rows = rows
            for value in vars(r).values():
                observer = getattr(value, 'observer', None)
                if observer is not None and getattr(observer.local, 'depth', 0):
                    observer.local.v2_rows = rows
                    observer.append(dict(kind='prepared_request_rows', frame=observer.local.frame,
                                         rank=r.rank, rows=rows))
            return result
        r._pin(self.runner, 'prepare_inputs', prepare, permanent=True)
        sample_original = self.runner.sample
        def sampler(hidden_states, input_batch, *args, **kwargs):
            if passthrough(r):
                return sample_original(hidden_states, input_batch, *args, **kwargs)
            reason = None
            try:
                require(self.sampling and input_batch is self.prepared, 'B3_SAMPLER_BATCH_CHANGED')
                self.validate_batch(input_batch)
                indices = field(input_batch, 'logits_indices')
                require(indices is not None and len(indices.shape) == 1
                        and indices.shape[0] == len(self.cached_rows['request_ids']),
                        'B3_LOGITS_INDICES_UNPROVEN')
            except (ValueError, TypeError, AttributeError, KeyError) as error:
                reason = str(error)
            self.agree(reason, self.cached_rows)
            self.sampler_call = True
            try:
                return sample_original(hidden_states, input_batch, *args, **kwargs)
            finally:
                self.sampler_call = False
        r._pin(self.runner, 'sample', sampler, permanent=True)
        super().bind()

    def execute(self, original):
        def call(scheduler, *args, **kwargs):
            if not scheduler.num_scheduled_tokens:
                return original(scheduler, *args, **kwargs)
            reason = None
            try:
                self.require_idle()
            except ValueError as error:
                reason = str(error)
            self.agree(reason)
            self.scheduled = dict(scheduler.num_scheduled_tokens)
            self.frame_sequence = self.runtime.sequence
            self.cached_rows = unknown()
            return original(scheduler, *args, **kwargs)
        return call

    def sample(self, wrapped):
        def call(*args, **kwargs):
            state = field(self.runner, 'execute_model_state')
            if self.scheduled is None:
                # Empty housekeeping has no protocol collective or model frame.
                require(state is None, 'B3_UNOWNED_SAMPLE_STATE')
                return None
            reason = None; rows = None
            try:
                batch = field(state, 'input_batch')
                require(batch is self.prepared and batch is not None, 'B3_SAMPLE_FRAME_MISMATCH')
                rows = self.validate_batch(batch)
                require(rows == self.cached_rows, 'B3_SAMPLE_ROWS_CHANGED')
            except (ValueError, TypeError, AttributeError, KeyError) as error:
                reason = str(error)
            self.agree(reason, rows)
            self.sampling = True
            try:
                from .matmul_sample import invoke
                result = invoke(self, wrapped, *args, **kwargs)
            except BaseException as error:
                self.runtime.quarantined = True
                self.runtime.failure = self.runtime.failure or type(error).__name__ + ':' + str(error)
                raise
            else:
                self.prepared = None
                self.scheduled = None
                return result
            finally:
                self.sampling = False
        return call

    def logits_ids(self, out):
        require(self.sampling and self.sampler_call, 'B3_LOGITS_OUTSIDE_SAMPLER')
        return list(self.cached_rows['request_ids'])

    def observed_logits(self, out):
        if out is None:
            return None
        n = len(self.cached_rows['request_ids'])
        require(out.ndim == 2 and out.shape[0] >= n, 'B3_LOGITS_ROWS_UNPROVEN')
        # The reviewed sampler computes padded rows then uses logits[:num_logits].
        # Capture only the real request rows; padding is never a request.
        return out[:n]

    def logits(self, wrapped, original):
        def call(*args, **kwargs):
            # Suspension disables mutation only. All peers still agree on the
            # sampler frame and keep row evidence for the automatic clean.
            if not self.sampler_call:
                # The reviewed prompt-logprob worker calls compute_logits again
                # after sample(). It is not a sampler read or a request-row hit.
                return original(*args, **kwargs)
            r = self.runtime
            reason = None
            if r.owner is not None and not getattr(r,'daily_suspended',False) and r.recipe['kind'] in ('logits', 'matmul'):
                hidden = args[0] if args else kwargs.get('hidden_states')
                if hidden is None or hidden.shape[0] != len(self.cached_rows['request_ids']):
                    reason = 'B3_PADDED_LOGITS_MUTATION_UNPROVEN'
            agreed = self.agree(reason, self.cached_rows)
            if (agreed is False or not self.cached_rows or
                    self.cached_rows.get('status') != 'OBSERVED'):
                # Unknown rows cannot become measurement evidence.
                return original(*args, **kwargs)
            return wrapped(*args, **kwargs)
        return call


def select_adapter(runtime):
    runner = runtime.runner
    prepared = (field(runner, 'req_states') is not None
                and all(binding_observation(runner, n)['admissible']
                        for n in ('prepare_inputs', 'sample_tokens', 'sample', 'execute_model')))
    stored = field(runner, 'input_batch') is not None and binding_observation(runner, 'execute_model')['admissible']
    require(prepared != stored, 'B3_RUNNER_INTERFACE_UNKNOWN_OR_AMBIGUOUS')
    protocol = 'prepared_batch' if prepared else 'stored_batch'
    if runtime.model_device.type == 'cpu':
        proof = dict(protocol=protocol, status='CPU_SIMULATION_ONLY', qualification_granted=False)
    else:
        from .runner_source_contracts import verify_runner
        try:
            proof = verify_runner(runner, protocol)
        except ValueError as error:
            from .daily_policy import enabled, warn
            # Only source proof is downgraded. Invalid bindings, closures,
            # state slots, ranks and per-call row joins still reject.
            if not enabled(runtime) or str(error) not in (
                    'B3_RUNNER_SOURCE_CONTRACT_UNPROVEN', 'B3_RUNNER_WRAPPER_SOURCE_UNPROVEN'):
                raise
            warning = warn(runtime, 'RUNNER_C37_SOURCE_UNVALIDATED', reason=str(error), protocol=protocol)
            proof = dict(protocol=protocol, status='UNVALIDATED', warning=warning, qualification_granted=False)
    return (PreparedBatchAdapter if prepared else RunnerAdapter)(runtime, proof)
