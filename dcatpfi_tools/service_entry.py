"""Entry points shared by installed blue dcat and the CFE registry."""
import os
import sys


def host():
    # Preserve the multiprocessing __mp_main__ initialisation contract.
    os.execv(sys.executable, [sys.executable, *(['-P'] if sys.version_info >= (3, 11) else []), '-B', '-m', 'dcatpfi_tools.service_api', *sys.argv[1:]])


def run(registry=False):
    from . import b3_cli, b3_registry
    from .b3_public_names import PUBLIC
    from fault_injection.b3.service_catalogue import CONTRACTS
    from .service_install import check_owners
    try:
        check_owners()
        if os.environ.get('DCAT_CAPABILITY_DEPLOYMENT'):
            raise ValueError('SERVICE_LEGACY_DEPLOYMENT')
        names = {n for n, v in PUBLIC.items() if v['internal_name'] in CONTRACTS}
        if len(names) != len(CONTRACTS):
            raise ValueError('SERVICE_NAME_MAPPING')
    except (ValueError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 4
    return b3_registry.main(names=names) if registry else b3_cli.main()


def dcat():
    return run()


def registry():
    return run(True)
