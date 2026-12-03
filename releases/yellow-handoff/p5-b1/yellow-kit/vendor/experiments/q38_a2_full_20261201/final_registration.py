"""Assemble L3 only from verified RF chains; preserve every source object.

This is an offline delivery tool. It cannot upgrade acceptance-only evidence,
invent deployment fields, or register an E0/failed item.
"""
import argparse
import json
from pathlib import Path

from acceptance_bundle import archive
from final_release_bundle import copy_objects
from dcatpfi_tools.records import (export_cfe, generate, hexsha, load, sha_file,
                                  verify_evidence, verify_l3)


def build(bundles, implementation_sha256, metadata, output):
    output = Path(output)
    if output.exists():
        raise ValueError('NEW_REGISTRATION_DIRECTORY_REQUIRED')
    if not hexsha(implementation_sha256) or not bundles:
        raise ValueError('RF_IDENTITY_AND_VERIFIED_BUNDLES_REQUIRED')
    checked, names = [], set()
    for directory in map(Path, bundles):
        path = directory / 'final-record.json'
        record = load(path)
        if not record.get('release_chain'):
            raise ValueError('RF_RELEASE_CHAIN_REQUIRED')
        verify_evidence(record, directory)
        if record['implementation_sha256'] != implementation_sha256:
            raise ValueError('RF_REGISTRATION_IMPLEMENTATION_MISMATCH')
        name = record['mechanism']
        if name in names:
            raise ValueError('DUPLICATE_RF_REGISTRATION')
        names.add(name)
        chain = load(directory / record['release_chain']['path'])
        env = load(directory / chain['final_environment']['path'])
        if any(not env.get(k) for k in ('profile', 'hardware_device_name', 'vllm', 'cann')):
            raise ValueError('REGISTRATION_ENVIRONMENT_FIELDS_REQUIRED')
        # All identity and evidence references still come from the checked chain.
        formal = dict(record, implementation_status='FORMAL_PASS',
            applicability='AVAILABLE', qualification_granted=True,
            deployment_id=env['profile'] + ':' + record['deployment_sha256'],
            deployment_identity=' / '.join(str(env[k]) for k in
                ('hardware_device_name', 'vllm', 'cann', 'profile')) + ' / TP' + str(env['tp']))
        checked.append((directory, path, formal))
    output.mkdir(parents=True)
    inputs, sources = [], []
    for directory, path, record in checked:
        copy_objects(directory, output)
        sources.append(dict(mechanism=record['mechanism'], source=archive(path, output)))
        inputs.append(record)
    result = generate(metadata, dict(implementation_sha256=implementation_sha256,
        records=inputs), {r['mechanism']: r['admission'] for r in inputs}, output)
    verify_l3(result['records'])
    cfe, included = export_cfe(metadata, result['records'], 'PRODUCT_REGISTERED')
    if set(included) != names:
        raise ValueError('REGISTERED_CFE_SET_MISMATCH')
    for name, value in (('l3.json', result), ('registration-sources.json', sources)):
        with (output / name).open('x', encoding='utf8', newline='\n') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
    with (output / 'registered.cfe').open('x', encoding='utf8', newline='\n') as stream:
        stream.write(cfe)
    return dict(status='RF_L3_VERIFIED', implementation_sha256=implementation_sha256,
        registered=len(included), mechanisms=included,
        files={name: sha_file(output / name) for name in
               ('l3.json', 'registration-sources.json', 'registered.cfe')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--bundles', nargs='+', required=True)
    parser.add_argument('--implementation-sha256', required=True)
    parser.add_argument('--metadata', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.bundles, args.implementation_sha256,
        load(args.metadata)['mechanisms'], args.output)))
