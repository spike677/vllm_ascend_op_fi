"""Build twice from git archive. Drivers are separate and may only use dcat and HTTP."""
from pathlib import Path
import io
import json
import sys
import tarfile
import tempfile
import zipfile

from check_squeeze_wheel19 import PACKAGES, run
from service_build_gate import verify as audit_dependencies
from q4_compare19 import D, KIT, R, sha, pack, check, read, digest

ROOT = D.parents[1]


def wheel(commit, dest):
    git = ['git', '--work-tree=.', '-c', 'core.bare=false']
    ref = run(git+['rev-parse', '--verify', '--end-of-options', commit+'^{commit}'], ROOT).decode().strip()
    data = run(git+['archive', '--format=tar', ref, 'pyproject.toml', *PACKAGES], ROOT)
    with tempfile.TemporaryDirectory(dir=ROOT/'.codex-tmp') as work:
        samples = []
        for k in ('first', 'second'):
            base = Path(work)/k
            with tarfile.open(fileobj=io.BytesIO(data)) as f:
                check(all(p.isfile() or p.isdir() for p in f), 'GIT_FILES')
                f.extractall(base, filter='data')
            run([sys.executable, '-I', '-B', '-m', 'pip', 'wheel', '--no-deps', '--no-build-isolation',
                 '--no-index', '--no-cache-dir', '--wheel-dir', str(base/'dist'), '.'], base)
            artifact, = (base/'dist').glob('*.whl')
            samples.append(artifact.read_bytes())
        check(samples[0] == samples[1], 'REPRODUCE')
        with zipfile.ZipFile(artifact) as f:
            graph = audit_dependencies(f)
            included = [p for p in f.namelist() if p.endswith('.py')]
            check(all((base/('src/'+p if p.startswith('demoncat/') else p)).read_bytes() == f.read(p) for p in included), 'SOURCE_DRIFT')
            check('fault_injection/b3/service_worker.py' in included, 'BINDING')
        name = dest / artifact.name
        name.write_bytes(samples[0])
    return dict(commit=ref, wheel=name.name, sha256=digest(name), clean_builds=2,
                archive=sha(data), verified_sources=len(included), dependencies=graph, qualification_granted=False)


def inputs(dest, ref, model='q4', operation='sweep', protocol=None):
    dest.mkdir(parents=True, exist_ok=False)
    check(model in ('q4','v41','q4-a3','v41-a3'), 'MODEL')
    check(operation in ('roles','roles-measure','roles-load') and model in ('q4','v41') or
          operation in ('roles-long','roles-long-measure','roles-long-load') and model=='v41' or
          operation=='sweep' or operation=='admission' and model in ('q4','v41') or operation=='plain' and model in ('q4','v41') or
          operation in ('load','admission-load') and model=='q4' or operation in ('multi','multi-measure','multi-plain','multi-load') and model=='v41',
          'OPERATION')
    (dest/'profile.json').write_bytes(pack(dict(model=model,operation=operation)))
    result = wheel(ref, dest)
    if operation.startswith('roles'):
        from service_trial21 import reviewed_scope
        reviewed_scope(result,read(dest/'profile.json'))
    (dest/'build.json').write_bytes(pack(result))
    check(digest(KIT) == read(R/'a2-check.json')['zip_sha256'], 'SAMPLE_DRIFT')
    with zipfile.ZipFile(KIT) as f:
        (dest/'prompts.json').write_bytes(f.read('profiles/qbatch-r2/request.json'))
    for src in (D/'service_window20.py', D/'service_trial20.sh', D/'service_probe20.py',
                D/'service_window_controller.py', D/'tp8_preflight21.py', D/'service_trial21.py', D/'service_executor20.py', D/'test_service_native20.py',
                D/'service_recovery20.py', D/'vocabulary_trial75.py', D/'service_load20.py',
                D/'d032_window19.py', D/'q4_field17.py', D.parent/'card_scan.py', D.parent/'p3_docker_inventory.py'):
        if src.suffix == '.py':
            compile(src.read_bytes(), src.name, 'exec')
        (dest/src.name).write_bytes(src.read_bytes())
    from service_trial21 import ORDER_WHEEL, OUTPUT_WHEEL, REPLAY_OUTPUT_WHEEL, SAMPLING_WHEEL, RANGE_WHEEL, RANGE_V41_WHEEL, DESTINATION_WHEEL, MASS_WHEEL
    if result['sha256'] in (ORDER_WHEEL,OUTPUT_WHEEL,REPLAY_OUTPUT_WHEEL,SAMPLING_WHEEL,RANGE_WHEEL,RANGE_V41_WHEEL,DESTINATION_WHEEL,MASS_WHEEL):
        source=D.parent/'service_validation'/{ORDER_WHEEL:'reduction.py',OUTPUT_WHEEL:'nonfinite.py',REPLAY_OUTPUT_WHEEL:'nonfinite.py',
                                                SAMPLING_WHEEL:'sampling.py',RANGE_WHEEL:'range_evidence.py',
                                                RANGE_V41_WHEEL:'range_evidence.py',DESTINATION_WHEEL:'destination_evidence.py',
                                                MASS_WHEEL:'replay_evidence.py'}[result['sha256']]
        compile(source.read_bytes(),source.name,'exec')
        (dest/source.name).write_bytes(source.read_bytes())
    if result['sha256']==RANGE_V41_WHEEL:
        source=D.parent/'service_validation'/'range_v41.py'
        compile(source.read_bytes(),source.name,'exec')
        (dest/source.name).write_bytes(source.read_bytes())
    from service_trial21 import SURVEY_BUILDS, ATTENTION_BUILDS, ATTENTION_RUNS
    if result['sha256'] in ATTENTION_BUILDS:
        check(protocol is None and ATTENTION_RUNS.get(model)==operation, 'OBSERVE_ONLY')
        source=D.parent/'service_validation'/'attention_survey.py'
        compile(source.read_bytes(),source.name,'exec')
        (dest/source.name).write_bytes(source.read_bytes())
    if result['sha256'] in SURVEY_BUILDS:
        check(operation=='roles-measure' and protocol is None, 'SURVEY_ONLY')
        source=D.parent/'service_validation'/'projection_survey.py'
        compile(source.read_bytes(),source.name,'exec')
        (dest/source.name).write_bytes(source.read_bytes())
    if protocol=='seeded-control':
        check(model=='q4' and operation=='plain' and result['sha256']==SAMPLING_WHEEL,
              'RANDOM_CONTROL_BUILD')
        source=D.parent/'service_validation'/'sampling_plain.py'
        compile(source.read_bytes(),source.name,'exec')
        (dest/source.name).write_bytes(source.read_bytes())
    elif protocol=='health':
        check(model=='v41' and operation=='multi-plain','HEALTH_SCOPE')
        source=D/'health_pair65.py'
        compile(source.read_bytes(),source.name,'exec')
        (dest/source.name).write_bytes(source.read_bytes())
    elif protocol=='range-control':
        check(operation=='plain' and model=='q4' and result['sha256']==RANGE_WHEEL,
              'RANGE_CONTROL_SCOPE')
        source=D.parent/'service_validation'/'range_plain.py'
        compile(source.read_bytes(),source.name,'exec')
        (dest/source.name).write_bytes(source.read_bytes())
        import importlib.util
        helper=importlib.util.spec_from_file_location('range_plain',source)
        control=importlib.util.module_from_spec(helper)
        helper.loader.exec_module(control)
        control.create(dest)
    elif protocol=='long-control':
        from service_trial21 import ROLE_WHEEL, text_waves
        check(operation=='multi-plain' and model=='v41' and result['sha256']==ROLE_WHEEL,'LONG_CONTROL_SCOPE')
        (dest/'long-control.json').write_bytes(pack(dict(waves=text_waves())))
    elif protocol=='role-control':
        from service_trial21 import ROLE_WHEEL, text_waves
        check(operation=='plain' and model=='q4' and result['sha256']==ROLE_WHEEL,'ROLE_CONTROL_SCOPE')
        (dest/'role-control.json').write_bytes(pack(dict(pairs=6,waves=text_waves())))
    elif protocol in ('index','index-pair'):
        from service_trial21 import INDEX_WHEEL, reviewed_scope, REVIEWED
        check(model=='v41' and operation=='multi-measure' and result['sha256']==INDEX_WHEEL and
              reviewed_scope(result,read(dest/'profile.json'))==REVIEWED,'INDEX_BUILD')
        for name in ('index_review52.py','index_run52.py'):
            source=D/name
            compile(source.read_bytes(),source.name,'exec')
            (dest/name).write_bytes(source.read_bytes())
        from index_run52 import protocol as index_protocol
        (dest/'index-protocol.json').write_bytes(pack(index_protocol(protocol=='index-pair')))
    elif protocol is not None:
        from sequence_control22 import create
        from service_trial21 import QSA_WHEEL
        check(protocol=='control-sequence' and model=='q4' and operation in ('plain','admission')
              and result['sha256']==QSA_WHEEL,'CONTROL_SEQUENCE_SCOPE')
        source=D/'sequence_control22.py'
        compile(source.read_bytes(),source.name,'exec')
        (dest/source.name).write_bytes(source.read_bytes())
        create(dest)
    contents = {p.name: digest(p) for p in sorted(dest.iterdir())}
    (dest/'inputs.json').write_bytes(pack(contents))
    contents['inputs.json'] = digest(dest/'inputs.json')
    (dest/'SHA256SUMS').write_bytes(''.join(h+'  '+n+'\n' for n, h in sorted(contents.items())).encode())
    print(result, contents['inputs.json'])


if __name__ == '__main__':
    inputs(Path(sys.argv[1]), *sys.argv[2:])
