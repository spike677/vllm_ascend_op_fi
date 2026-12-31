"""Entry points shared by installed blue dcat and the CFE registry."""
from contextvars import ContextVar
import os
import sys


# Offline archive adapters set this explicitly. CLI help and ordinary
# clients must not load the Worker stack or require a local Torch install.
_archive = ContextVar('service_archive', default=None)


def host():
    # Preserve the multiprocessing __mp_main__ initialisation contract.
    os.execv(sys.executable, [sys.executable, *(['-P'] if sys.version_info >= (3, 11) else []), '-B', '-m', 'dcatpfi_tools.service_api', *sys.argv[1:]])


def run(registry=False):
    from .service_install import check_owners
    try:
        check_owners()
        if os.environ.get('DCAT_CAPABILITY_DEPLOYMENT'):
            raise ValueError('SERVICE_LEGACY_DEPLOYMENT')
        from .effect_client import route
        result = route(sys.argv[1:], registry)
        if result is not None:
            return result
        # The legacy overlay also owns b3_cli, b3_registry and b3_public_names.
        # Resolve those modules only after checking installation ownership.
        from . import b3_cli, b3_registry
        from .b3_public_names import precision_commands, resident_entry, RESIDENT_CODES, RESIDENT_SCALES
        from fault_injection.b3.bindings.config import settings, sampling_family
        visible = None
        try:
            cfg = settings()
            names = precision_commands(cfg)
            if cfg:
                from .service_dedicated_worker import scope
                from .b3_public_names import service_public_names
                active = scope()
                visible = {k for k, v in service_public_names(model=sampling_family()).items()
                           if v['internal_name'] in active}
        except (ValueError, OSError, KeyError, TypeError) as exc:
            if 'export-cfe' in sys.argv[1:2]:
                print(str(exc), file=sys.stderr)
                return 4
            # No request can have left this process. Keep the normal receipt
            # path and never redirect a broken native configuration to HTTP.
            failure = b3_cli.transport_failure(exc)
            return (b3_registry if registry else b3_cli).main(
                names=precision_commands(None), transport=lambda action,payload: failure)
        resident=None
        task=None
        if _archive.get() is not None:
            from .service_dedicated_worker import replay
            task=replay()
        if task in (RESIDENT_CODES,RESIDENT_SCALES):
            if (os.environ.get('DCAT_DEDICATED_DP')!='isolated-q4-2x2'
                    or os.environ.get('DCAT_DEDICATED_RECOVERY')!='RESTART_REQUIRED'
                    or os.environ.get('DCAT_B3_URL')):
                raise ValueError('SERVICE_RESIDENT_DECLARATION_REQUIRED')
            public,_=resident_entry(task)
            visible = None
            names={public}
            resident=task
    except (ValueError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 4
    from .service_socket import call
    # Only the explicit, isolated historical launcher uses its local HTTP transport.
    native = bool(cfg) or os.environ.get('DCAT_SERVICE_ENABLED') == '1' or bool(os.environ.get('DCAT_SERVICE_SOCKET'))
    if os.environ.get('DCAT_B3_URL') and (native or _archive.get() is None):
        print('SERVICE_CONFLICTING_CONTROL', file=sys.stderr)
        return 4
    transport = None if not native and os.environ.get('DCAT_B3_URL') else call
    if registry and resident:
        return b3_registry.main(names=names,transport=transport,resident_task=resident)
    return (b3_registry if registry else b3_cli).main(names=names, visible=visible, transport=transport)


def dcat():
    return run()


def registry():
    return run(True)
