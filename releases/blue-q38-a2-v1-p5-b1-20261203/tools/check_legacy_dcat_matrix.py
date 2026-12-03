"""Execute the legacy reference parser and registry against an explicit CPU session fixture.

This verifies frontend contracts, not a Yellow ELF or NPU execution. The fixture
aggregates profiles for catalog coverage; it is not a deployment configuration.
"""
import argparse
import contextlib
import copy
import io
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from dcatpfi_tools import dcat_compat, registry, sessions
from dcatpfi_tools.records import Refusal, digest, export_cfe, load, sha_file


def run(authority, output, yellow_evidence=None):
    output = Path(output)
    if output.exists():
        raise ValueError('NEW_MATRIX_OUTPUT_REQUIRED')
    doc = load(authority)
    records = [copy.deepcopy(r['l3']) for r in doc['records']]
    metadata_path = Path(registry.__file__).with_name('metadata.json')
    metadata = load(metadata_path)['mechanisms']
    if len(records) != 49 or len({r['mechanism'] for r in records}) != 49:
        raise ValueError('EXACT_49_REQUIRED')
    candidates = []
    for r in records:
        # Fixture tokens are explicitly synthetic; no authority is installed.
        token = digest(dict(cpu_fixture=r['mechanism']))
        r['admission_record_sha256'] = token
        r.pop('registration_sha256', None); r['registration_sha256'] = digest(r)
        candidates.append(dict(mechanism=r['mechanism'], mode='PRODUCT_REGISTERED',
            registration_sha256='f'*64, admission_record_sha256=token))
    info = dict(session_name='CPU_REFERENCE_ONLY', socket_path='/cpu-fixture/not-a-socket',
        deployment_identity='CPU_REFERENCE_ONLY', deployment_sha256='f'*64,
        mode='PRODUCT_REGISTERED', candidates=candidates)
    cfe, names = export_cfe(metadata, records, 'PRODUCT_REGISTERED')
    if set(names) != {r['mechanism'] for r in records}:
        raise ValueError('CFE_49_EXPORT_REQUIRED')
    results = []; active = None; connected = False

    def select(*args, required=True, **kwargs):
        if connected:
            return copy.deepcopy(info)
        if required:
            raise Refusal('NO_PRODUCT_SESSION', 5)
        return None

    def invoke(cli, path, action, mechanism=None):
        nonlocal active
        if path != info['socket_path']:
            raise AssertionError('CPU_FIXTURE_PATH_CHANGED')
        if action == 'enable':
            if active is not None:
                raise Refusal('CPU_FIXTURE_ALREADY_ENABLED')
            active = mechanism
        body = dict(schema='demoncat.product.cli.v1', exit_code=0,
                    mechanism=active, enabled=active is not None,
                    evidence_kind='CPU_SESSION_FIXTURE_NO_NPU')
        if action == 'disable':
            active = None; body['enabled'] = False
        return body

    def subprocess_reference(args, **kwargs):
        if args[0] != 'dcatpfi-registry':
            raise AssertionError('NON_REGISTRY_EXECUTED')
        return SimpleNamespace(returncode=registry.main(
            ['--metadata', str(metadata_path), '--l3-registry', str(l3), *args[1:]]))

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp); l3 = root/'l3.json'; config = root/'cfe.cnf'
        l3.write_text(json.dumps(dict(records=records)), encoding='utf8')
        config.write_text(cfe, encoding='utf8')
        def case(command, expected, needle, config_path=config):
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream), patch.object(sessions, 'select', select), \
                 patch.object(sessions, 'invoke', invoke), \
                 patch('subprocess.run', subprocess_reference):
                code = dcat_compat.main([command, '--cfe', str(config_path)])
            text = stream.getvalue()
            results.append(dict(command='dcat '+json.dumps(command, ensure_ascii=False),
                session='CPU_SESSION_FIXTURE' if connected else 'NO_SESSION',
                expected_exit=expected, actual_exit=code, expected_output_contains=needle,
                output=text, passed=code == expected and needle in text))

        classes = sorted({r['class_id'] for r in records})
        for connected in (False, True):
            for name in names:
                case('show '+name, 0, name)
                for verb in ('inject', 'query', 'clean'):
                    case(verb+' '+name, 0 if connected else 5,
                         name if connected else 'NO_PRODUCT_SESSION')
            case('list fault', 0, '会话=')
            case('list fault (all) values (true)', 0, names[0])
            for cls in classes:
                case('list fault (class) values ('+cls+')', 0, cls if connected else '会话=')
            case('query fault', 0 if connected else 5,
                 'CPU_SESSION_FIXTURE_NO_NPU' if connected else 'NO_PRODUCT_SESSION')
            case('inject 99.unknown', 4, 'UNKNOWN')
            for verb in ('show', 'inject', 'query', 'clean'):
                case(verb+' unknown.mechanism', 4, 'UNKNOWN')
                case(verb+' '+names[0]+' extra', 2, 'PARAMETERS_NOT_SUPPORTED_V1')
            # Different required variable, so mechanism identity remains valid.
            bad_required = root/'missing.cnf'
            bad_required.write_text(cfe.replace('enable $mechanism$', 'enable $missing_value$'), encoding='utf8')
            case('inject '+names[0], 2, 'TEMPLATE_REQUIRED_VALUE_MISSING', bad_required)
            bad_program = root/'program.cnf'
            bad_program.write_text(cfe.replace('+ = dcatpfi-registry ', '+ = untrusted-executable '), encoding='utf8')
            case('inject '+names[0], 5, 'TEMPLATE_EXECUTABLE_REFUSED', bad_program)
    report = dict(schema='dcat.legacy.reference_matrix.v1',
        status='PASSED' if all(r['passed'] for r in results) else 'FAILED',
        evidence_kind='EXECUTED_REFERENCE_PARSER_AND_REGISTRY_WITH_CPU_SESSION_FIXTURE',
        limitations=['No Yellow ELF executed', 'No model/provider/permit installed',
                     'Combined catalog fixture is not a multi-profile runtime deployment'],
        authority_input_sha256=sha_file(authority), mechanisms=len(names), cases=len(results),
        passed=sum(r['passed'] for r in results), rows=results,
        source_sha256={str(p): sha_file(p) for p in
            (Path(__file__), Path(dcat_compat.__file__), Path(registry.__file__), Path(sessions.__file__))})
    if yellow_evidence:
        evidence=Path(yellow_evidence)
        raw=evidence.read_text(encoding='utf-8-sig')
        binary_sha='8a4d7145a3019d1dbada804cb5dcaaf10298230c5db6b61446bab73cc0b3a5c8'
        if binary_sha not in raw or '196' not in raw or '512d41c5403b1fe0a65861ffe70da9a84a1e93a534e132fd31a01fdc32844ae9' not in raw:
            raise ValueError('YELLOW_REFERENCE_TEXT_IDENTITY_MISMATCH')
        # Only assertions explicitly present in the supplied Yellow text.
        for row in results:
            if row['session']!='NO_SESSION':continue
            command=json.loads(row['command'][5:])
            words=command.split()
            explicit=(len(words)==2 and words[0] in ('show','inject','query','clean') and words[1] in names)
            explicit=explicit or command.startswith('list fault') or command=='query fault'
            explicit=explicit or command in ('inject 99.unknown','inject 18.api_half extra','show 18.api_half extra','inject 15.alias_detach extra')
            explicit=explicit or row['expected_output_contains'] in ('TEMPLATE_REQUIRED_VALUE_MISSING','TEMPLATE_EXECUTABLE_REFUSED')
            if not explicit:continue
            expected=row['expected_exit']
            row['yellow_reported_exit']=expected
            row['yellow_consistent']=row['actual_exit']==expected
            row['yellow_evidence_kind']='LOCAL_ARCHIVED_TEXT_NOT_EXECUTED_YELLOW_ELF'
        report['yellow_reference']=dict(text_sha256=sha_file(evidence),patched_binary_sha256=binary_sha,
            reported_49_by_4_no_session=True,compared=sum('yellow_consistent' in r for r in results),
            matching=sum(r.get('yellow_consistent') is True for r in results),
            fixed_console_text_verified=False)
    output.mkdir(parents=True)
    (output/'legacy-dcat-test-matrix.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    lines = ['# 旧版 dcat 参考测试矩阵', '',
        '实际执行蓝区 dcat-compat 和 registry；会话传输由 CPU 夹具提供。不是黄区 ELF 或 NPU 验收。', '',
        f"结果：{report['status']}，{report['passed']}/{report['cases']}。", '',
        '|命令|会话|期望/实际 exit|输出要点|蓝区结果|黄区文字对照|', '|---|---|---|---|---|---|']
    lines += [f"|`{r['command']}`|{r['session']}|{r['expected_exit']}/{r['actual_exit']}|{r['expected_output_contains']}|{'PASS' if r['passed'] else 'FAIL'}|{('一致' if r['yellow_consistent'] else '不一致') if 'yellow_consistent' in r else '无现场会话对照'}|" for r in results]
    (output/'legacy-dcat-test-matrix.md').write_text('\n'.join(lines)+'\n', encoding='utf8')
    return {k:v for k,v in report.items() if k not in ('rows', 'source_sha256')}


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--authority', required=True); p.add_argument('--output', required=True);p.add_argument('--yellow-evidence')
    report = run(**vars(p.parse_args())); print(json.dumps(report)); raise SystemExit(0 if report['status']=='PASSED' else 1)
