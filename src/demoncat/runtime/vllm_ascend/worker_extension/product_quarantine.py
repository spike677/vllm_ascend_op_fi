"""Sticky C fallback for unproven transient/Native model failure boundaries.

The trusted deployment must keep the backend private and wrap submissions in
request(). This does not catch model hooks or invent an A/B recovery proof.
"""
from contextlib import contextmanager, nullcontext
from copy import deepcopy


class ProductQuarantine:
    def _quarantine(self, error, boundary):
        with self._lock:
            if self.model_failure is None:
                self.model_failure = dict(classification='C', item_status='FAILED',
                    recovery_required=True, error=repr(error), boundary=boundary,
                    owner=self.identity.owner, generation=self.identity.generation,
                    ranks=[dict(rank=m['rank'], classification='C',
                        evidence='GROUP_QUARANTINE_NOT_A_RANK_RECOVERY_PROOF') for m in self.members])
            return deepcopy(self.model_failure)

    def _require_available(self):
        if (self.model_failure or {}).get('recovery_required') is True:
            raise ValueError('PRODUCT_RECOVERY_REQUIRED_SERVICE_RESTART')

    def readiness(self):
        with self._lock:
            unsafe=(self.model_failure or {}).get('recovery_required') is True
            return dict(ready=not unsafe, http_status=503 if unsafe else 200,
                        recovery_required=unsafe)

    def failure_audit(self):
        """Never infer zero leases from a disconnected Worker or failed RPC."""
        with self._lock:
            return dict(recovery_required=(self.model_failure or {}).get('recovery_required') is True,
                        model_failure=deepcopy(self.model_failure),
                        resources_zero=None, lease_count=None,
                        note='Use actual Worker audit for resource counts; failure audit proves no release')

    @contextmanager
    def request(self):
        """Private-backend submission boundary; validate input before entering.

        A failed/aborted submitted request may have left device state uncertain.
        Quarantine immediately, retain the first exception, and never poll a
        possibly dead rank or attempt tensor restoration from this boundary.
        """
        # Keep the trusted submission and complete response in one host turn.
        # Never hold the gate for B8: its real concurrent decode is the trigger.
        gate = self._lock if self.config.mechanism != 'quant.batch_shared_scale' else nullcontext()
        with gate:
            with self._lock:self._require_available()
            try:
                yield
            except BaseException as error:
                self._quarantine(error, 'submitted_request_without_recovery_proof')
                raise
