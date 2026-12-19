"""Entry points shared by installed blue dcat and the CFE registry."""
import os
import sys


def host():
    # Preserve the multiprocessing __mp_main__ initialisation contract.
    os.execv(sys.executable, [sys.executable, *(['-P'] if sys.version_info >= (3, 11) else []), '-B', '-m', 'dcatpfi_tools.service_api', *sys.argv[1:]])


def run(registry=False):
    from .service_install import check_owners
    try:
        check_owners()
        if os.environ.get('DCAT_CAPABILITY_DEPLOYMENT'):
            raise ValueError('SERVICE_LEGACY_DEPLOYMENT')
        # The legacy overlay also owns b3_cli, b3_registry and b3_public_names.
        # Resolve those modules only after checking installation ownership.
        from . import b3_cli, b3_registry
        from .b3_public_names import service_public_names, resident_entry, RESIDENT_CODES, RESIDENT_SCALES
        from fault_injection.b3.service_catalogue import CONTRACTS
        names = {n for n, v in service_public_names().items() if v['internal_name'] in CONTRACTS}
        if len(names) != len(CONTRACTS):
            raise ValueError('SERVICE_NAME_MAPPING')
        resident=None
        task=os.environ.get('DCAT_DEDICATED_TASK')
        if task in (RESIDENT_CODES,RESIDENT_SCALES):
            if (os.environ.get('DCAT_DEDICATED_DP')!='isolated-q4-2x2'
                    or os.environ.get('DCAT_DEDICATED_RECOVERY')!='RESTART_REQUIRED'
                    or os.environ.get('DCAT_B3_URL')):
                raise ValueError('SERVICE_RESIDENT_DECLARATION_REQUIRED')
            public,_=resident_entry(task)
            names={public}
            resident=task
    except (ValueError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 4
    from .service_socket import call
    # Only the explicit, isolated historical launcher uses its local HTTP transport.
    native = os.environ.get('DCAT_SERVICE_ENABLED') == '1' or bool(os.environ.get('DCAT_SERVICE_SOCKET'))
    if native and os.environ.get('DCAT_B3_URL'):
        print('SERVICE_CONFLICTING_CONTROL', file=sys.stderr)
        return 4
    transport = None if not native and os.environ.get('DCAT_B3_URL') else call
    if registry and resident:
        return b3_registry.main(names=names,transport=transport,resident_task=resident)
    return (b3_registry if registry else b3_cli).main(names=names, transport=transport)


def dcat():
    return run()


def registry():
    return run(True)
