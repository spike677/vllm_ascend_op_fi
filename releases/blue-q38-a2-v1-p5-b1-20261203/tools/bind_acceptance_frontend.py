"""Create an unqualified acceptance view from a live trusted session's list.

This tool only queries capabilities. It never installs a permit or registry,
attaches a provider, enables a fault, or copies formal admission tokens.
"""
import argparse
import json
from pathlib import Path

from dcatpfi_tools.records import digest, export_cfe, hexsha, load, verify_l3
from dcatpfi_tools.sessions import handshake


def records_from_capabilities(info, metadata):
    if info.get('mode') != 'PRODUCT_ACCEPTANCE_ONLY' or not hexsha(info.get('deployment_sha256')):
        raise ValueError('LIVE_ACCEPTANCE_SESSION_REQUIRED')
    by = {r['mechanism']: r for r in metadata}
    rows = []
    for capability in info.get('candidates', []):
        name = capability.get('mechanism')
        if (name not in by or any(r['mechanism'] == name for r in rows)
                or capability.get('mode') != 'PRODUCT_ACCEPTANCE_ONLY'
                or capability.get('registration_sha256') != info['deployment_sha256']
                or capability.get('product_qualified') is not False
                or capability.get('admission_record_sha256') is not None
                or not isinstance(capability.get('range'), dict) or not capability['range']):
            raise ValueError('ACCEPTANCE_CAPABILITY_INVALID')
        row = dict(mechanism=name, class_id=by[name]['class_id'],
            mode='PRODUCT_ACCEPTANCE_ONLY', implementation_status='CPU_PASSED',
            applicability='ACCEPTANCE_REQUIRED', qualification_granted=False,
            deployment_sha256=info['deployment_sha256'], deployment_id=info['deployment_sha256'],
            deployment_identity='LIVE_TRUSTED_ACCEPTANCE_SESSION:' + info['deployment_sha256'],
            range=capability['range'], status_basis='CAPABILITY_FORMAT_CHECK_ONLY_NOT_NPU_ACCEPTANCE')
        row['registration_sha256'] = digest(row)
        rows.append(row)
    if not rows:
        raise ValueError('ACCEPTANCE_CAPABILITIES_EMPTY')
    verify_l3(rows)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--socket', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--product-cli', default='dcatpfi-product')
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('NEW_ACCEPTANCE_VIEW_DIRECTORY_REQUIRED')
    import dcatpfi_tools
    metadata = load(Path(dcatpfi_tools.__file__).parent / 'metadata.json')['mechanisms']
    _, info = handshake(a.product_cli, a.socket)
    rows = records_from_capabilities(info, metadata)
    cfe, names = export_cfe(metadata, rows, 'PRODUCT_ACCEPTANCE_ONLY')
    if set(names) != {r['mechanism'] for r in rows}:
        raise ValueError('ACCEPTANCE_CFE_NAME_SET_MISMATCH')
    a.output.mkdir(parents=True)
    (a.output / 'acceptance-l3.json').write_text(json.dumps(dict(records=rows), ensure_ascii=False, indent=2) + '\n', encoding='utf8', newline='\n')
    (a.output / 'acceptance.cfe').write_text(cfe, encoding='utf8', newline='\n')
    (a.output / 'capabilities.json').write_text(json.dumps(info, ensure_ascii=False, indent=2) + '\n', encoding='utf8', newline='\n')
    print(json.dumps(dict(status='ACCEPTANCE_VIEW_BOUND_NOT_QUALIFIED', mechanisms=names,
        deployment_sha256=info['deployment_sha256'], qualification_granted=False)))


if __name__ == '__main__':
    main()
