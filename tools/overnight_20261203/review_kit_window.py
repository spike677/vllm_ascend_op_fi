"""Read-only review of a completed kit window; never changes its originals."""
import argparse, hashlib, json
from pathlib import Path, PurePosixPath


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def audit(value):
    require(sorted(r['rank'] for r in value['ranks']) == [0, 1], 'AUDIT_RANKS')
    require(all(r[k] == 0 for r in value['ranks'] for k in ('leases', 'owners', 'bindings', 'wrappers')), 'AUDIT_RESOURCES')
    require(sorted(r['rank'] for r in value['formal']) == [0, 1], 'PERMIT_AUDIT_RANKS')
    require(all(r['permit_present'] is False for r in value['formal']), 'PERMIT_PRESENT')


def review(root, manifest_sha, original_root=None):
    read = lambda name: json.loads((root / name).read_bytes())
    window, state, service = read('window.json'), read('kit-state.json'), read('service/service.json')
    require(window['status'] == 'PASSED' and service['status'] == 'PASSED', 'WINDOW_OR_SERVICE_FAILED')
    require(window['kit_manifest_sha256'] == state['kit_sha256'] == manifest_sha, 'KIT_IDENTITY_MISMATCH')
    require(window['rollback_exit'] == 0 and window['isolation_removed'] and window['cfe_restored'], 'ROLLBACK_INCOMPLETE')
    required = ['host_setup', 'start_service'] + ['T' + str(i) for i in range(8)] + ['rollback']
    evidence_count = 0
    for name in required:
        stage = state['steps'][name]
        require(stage['status'] == 'PASSED', 'STAGE_FAILED:' + name)
        for relative, expected in stage['evidence'].items():
            path = (root / relative).resolve()
            require(path.is_relative_to(root) and digest(path) == expected, 'EVIDENCE_SHA:' + relative)
            evidence_count += 1
    for path in (root / 'raw').glob('*.json'):
        value = json.loads(path.read_bytes())
        if 'argv' not in value:
            continue
        for stream in ('stdout', 'stderr'):
            original = ((root / PurePosixPath(value[stream]).relative_to(PurePosixPath(original_root))).resolve()
                        if original_root else Path(value[stream]).resolve())
            require(original.is_relative_to(root) and digest(original) == value[stream + '_sha256'], 'COMMAND_ORIGINAL_SHA')
    def commands(stage):
        paths=[root/p for p in state['steps'][stage]['evidence'] if p.endswith('-dcat.json')]
        return [json.loads(p.read_bytes()) for p in sorted(paths,key=lambda p:int(p.name.split('-',1)[0]))]
    negative_codes={name:[r['exit_code'] for r in commands(name)] for name in ('T1','T6')}
    require(negative_codes['T1']==[0,4,2], 'T1_RETURN_CODES')
    require(negative_codes['T6']==[0,4,0,4,4,2,4], 'T6_RETURN_CODES')
    require(sorted(r['rank'] for r in service['installed_workers']) == [0, 1], 'INSTALL_RANKS')
    require(all(r['status'] == 'INSTALLED_WHEEL_IMPORTS_PROVEN' for r in service['installed_workers']), 'INSTALL_ORIGIN')
    install = read('service/install.json')
    require(install['passed'] is True and install['installed_files_checked'] == 481, 'INSTALL_FILE_BYTES')
    require(install['source_commit'] == 'f326802771fc6733a5c2fbad178f42e799a63dfa', 'FROZEN_PRODUCT_SOURCE')
    availability = read('availability-49.json')['items']
    require(len(availability) == len({r['mechanism'] for r in availability}) == 49, 'AVAILABILITY_SCOPE')
    t2=commands('T2');require(len(t2)==50 and t2[0]['exit_code']==0,'T2_ALL_COMMANDS')
    for row, command in zip(availability,t2[1:]):
        require(command['argv'][-1]=='show '+row['mechanism'],'T2_MECHANISM_JOIN')
        require(command['exit_code']==(0 if row['availability']=='AVAILABLE' else 4),'T2_RETURN_CODE')
    effects = []
    for name in ('18.variance_under4', 'external.row14_int8_token_post', 'external.module_input_gain'):
        case = read('case-' + name + '.json')
        select = lambda response: [{k: r.get(k) for k in ('text', 'logprobs', 'token_ids', 'finish_reason')} for r in response['choices']]
        require(select(case['baseline']) == select(case['health']), 'OFF_NOT_EXACT:' + name)
        require(select(case['baseline']) != select(case['fault']), 'NO_EFFECT:' + name)
        require(all(case['clean']['recovery']['recovery'].get(k) is True for k in ('bytes_restored', 'resources_zero', 'canary_exact', 'restored')), 'RESTORE:' + name)
        audit(case['audit'])
        effects.append(dict(mechanism=name,case_sha256=digest(root/('case-'+name+'.json')), effect=True, off_exact=True, zero_resources=True))
    continuous = read('T7-continuous.json')
    require(continuous['requests'] == continuous['query']['completed_requests'] == 30, 'CONTINUOUS_REQUESTS')
    require(continuous['query_bytes'] < 256*1024 and continuous['query']['counts']['complete'], 'CONTINUOUS_BOUND_OR_COUNTS')
    require(continuous['off_exact'] is True, 'CONTINUOUS_OFF')
    audit(continuous['audit'])
    audit(read('service/host-complete.json')['audit'])
    return dict(status='PASSED',kind='BLUE_A2_KIT_VALIDATION_NOT_YELLOW_ACCEPTANCE',root=str(root),
        kit_manifest_sha256=manifest_sha,window_sha256=digest(root/'window.json'),state_sha256=digest(root/'kit-state.json'),
        service_sha256=digest(root/'service/service.json'),checked_evidence_files=evidence_count,stages=required,
        availability_items=49,installed_files_checked=481,negative_codes=negative_codes,effects=effects,continuous_requests=30,query_bytes=continuous['query_bytes'],
        isolation_removed=True,cfe_restored=True,qualification_granted=False)


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--manifest-sha',required=True);p.add_argument('--original-root')
    a=p.parse_args();print(json.dumps(review(a.root.resolve(),a.manifest_sha,a.original_root),indent=2))
