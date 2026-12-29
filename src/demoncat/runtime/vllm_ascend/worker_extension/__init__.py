"""One vLLM Worker extension. Keep CLI imports independent of Torch and vLLM."""
from threading import RLock

__all__ = ['DemonCATWorkerExtension']

# vLLM mixes the extension into an existing Worker. No constructor or
# additional public helpers: the executor exposes methods through RPC.
_control_lock = RLock()


class DemonCATWorkerExtension:
    def dcat_effect(self, payload):
        from dcatpfi_tools.effect_worker import dcat_effect
        with _control_lock:
            return dcat_effect(self, payload)

    def dcat_service(self, stage, data):
        from dcatpfi_tools.service_dedicated_worker import dcat_service
        with _control_lock:
            return dcat_service(self, stage, data)

    def dcat_visual_step(self, stage, data):
        from dcatpfi_tools.service_dedicated_worker import dcat_visual_step
        with _control_lock:
            return dcat_visual_step(self, stage, data)

    def dcat_reload_evidence(self, stage, data):
        from dcatpfi_tools.service_dedicated_worker import dcat_reload_evidence
        with _control_lock:
            return dcat_reload_evidence(self, stage, data)

    def dcat_resident_readback(self, data):
        from dcatpfi_tools.service_dedicated_worker import dcat_resident_readback
        with _control_lock:
            return dcat_resident_readback(self, data)
