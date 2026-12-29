"""Offline R0 replay of the installed row 9 contract and its two distinct tasks.

Never import the archived framework. Use its bytes only to exercise the old
source guard, independently of the CPU consumer tests. No product dependency.
"""
import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

from dcatpfi_tools.service_install import installed_files
from fault_injection.b3 import service_qsa_input as qsa
from fault_injection.b3.service_catalogue import CONTRACTS
from fault_injection.b3.service_quant_roles import EDGES

NAME = 'b3.row9.quant_saturation'


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open('rb') as f:
        import hashlib
        return hashlib.file_digest(f, 'sha256').hexdigest()


def source_replay(stack, alternative):
    """Record dev179 behavior. AST equality is a fixture control, not admission."""
    paths = {name: stack / (name.replace('.', '/') + '.py')
             for name in (qsa.QSA, *qsa.SOURCES)}
    results = {}
    with TemporaryDirectory() as folder:
        for variant, name, src in (
            ('qsa', qsa.QSA, paths[qsa.QSA]),
            ('alternate_qsa', qsa.QSA, alternative),
            ('preparation', qsa.QSA + '_projection_quant', paths[qsa.QSA + '_projection_quant']),
        ):
            # The second QSA file is a substitution only. Companion files stay fixed.
            modules = {n: SimpleNamespace(__file__=p) for n, p in paths.items()}
            modules[name].__file__ = src
            original = src.read_bytes()
            clone = Path(folder) / src.name
            clone.write_bytes(original + b'\n# R0 comment only\n')
            check(ast.dump(ast.parse(original)) == ast.dump(ast.parse(clone.read_bytes())),
                  'NOT_COMMENT_ONLY')
            with patch.dict(sys.modules, modules):
                _, fingerprint, _ = qsa.review_sources()
                modules[name].__file__ = clone
                try:
                    qsa.review_sources()
                except ValueError as exc:
                    observed = str(exc)
                else:
                    observed = 'accepted'
            results[variant] = dict(module=name, original=digest(src), commented=digest(clone),
                                    unchanged_ast=True, original_label=qsa.PATHS[fingerprint],
                                    dev179_result=observed)
    return dict(fixtures=results, file_guard_only=True,
                stack={n:digest(p) for n, p in paths.items()})


def evidence(row, kit, registry, windows):
    matches = [case for case in row['blue'] if case['wheel'] == kit['wheel']]
    check(len(matches) == 1, 'WINDOW_AMBIGUOUS')
    case = matches[0]
    name = Path(case['source']).name
    report = registry / name
    archive = windows / ('dcat-blue-1215-service-' + name.removesuffix('-review.json')) / 'evidence.tar.gz'
    review = json.loads(report.read_bytes())
    check(digest(archive) == review['archive'] == case['archive'] and
          review['wheel'] == kit['wheel'] and review['implementation'] == kit['implementation']
          and review['release']['exit'] == 0 and review['release']['removed'] is True,
          'EVIDENCE_IDENTITY')
    check(review['protocol'] == row['task'] and review['scope'] == row['target_filter']
          and case['topology'] == 'DP2_TP1_EP2' and review['partial_scope'] is True,
          'TASK_BINDING')
    cycles = {}
    for cycle in review['cycles']:
        if cycle['variant'] != NAME:
            continue
        program = cycle['program']
        selected = case['observed'][program]
        check(program not in cycles and cycle['public'] == row['public']
              and cycle['version'] == row['operation']['semantic_version']
              and cycle['states_restored'] is True and all(cycle[k] == selected[k] for k in
                  ('hits', 'readers', 'generation', 'states_restored', 'restored_equal')),
              'CYCLE_MISMATCH')
        workers = []
        for item, hit, read in zip(cycle['distribution'], cycle['hits'], cycle['readers'], strict=True):
            if row['task'] == 'q4-dp-queries':
                check(item['reads'] == read == 2 * item['routes']['shared'] and
                      item['hits'] == hit and item['producers'] == item['routes']['shared']
                      and len(item['path_changes']) == cycle['binding_coverage'], 'QSA_READ_EDGE')
                workers.append({k:item[k] for k in
                    ('producers', 'routes', 'sizes', 'valid_rows', 'changed_rows', 'reads')})
            else:
                check(item['active_pairs'] == item['changed']['w13'] and item['changed']['w2'] == 0
                      and cycle['admitted_roles'] == ['w13'] and not cycle['all_experts_observed'],
                      'EXPERT_READ_EDGE')
                workers.append(dict(changed=item['changed'], remote_to_idle=item['remote_to_idle'],
                                    unseen_slots=sum(len(p['unseen']) for p in item['by_path'].values())))
        check(len(workers) == len(case['ranks']), 'EVIDENCE_MEMBERS')
        cycles[program] = dict(workers=workers, **selected)
    check(set(cycles) == {'dcat', 'dcatpfi-registry'}, 'ENDPOINTS')
    return dict(report=name, report_sha256=digest(report), archive_sha256=case['archive'],
                topology=case['topology'], ranks=case['ranks'], reader=case['reader'],
                filter=row['target_filter'], recovery=row['recovery'],
                key_scope=row['projection'], cycles=cycles)


def replay(args):
    check(digest(args.kit) == args.kit_sha256, 'KIT')
    with ZipFile(args.kit) as z:
        index = json.loads(z.read('index.json'))
        check(sha256(z.read(index['wheel_name'])).hexdigest() == index['wheel']
              and installed_files()['sha256'] == index['implementation'], 'INSTALL')
    spec = CONTRACTS[NAME]
    tasks = {}
    for task in ('q4-dp-queries', 'q4-ep-stack'):
        row, = [r for r in index['tasks'][task]['records'] if r['internal'] == NAME]
        operation = dict(mode=spec.mode, gain=spec.gain, primitive_id=EDGES[spec.mode].operation,
                         semantic_version=spec.version)
        check(row['operation'] == operation and row['task'] == task and row['rows'] == [9],
              'CONTRACT')
        tasks[task] = evidence(row, index, args.service20, args.windows)
    check(tasks['q4-dp-queries']['filter'] != tasks['q4-ep-stack']['filter'], 'TASK_OVERLAP')
    return dict(baseline='dev179', kit_sha256=args.kit_sha256, wheel=index['wheel'],
                implementation=index['implementation'], internal=NAME, operation=operation, tasks=tasks,
                source=source_replay(args.stack, args.alternate_qsa),
                live_execution=False, qualification_granted=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for flag in ('kit', 'service20', 'windows', 'stack', 'alternate-qsa'):
        parser.add_argument('--' + flag, type=Path, required=True)
    parser.add_argument('--kit-sha256', required=True)
    print(json.dumps(replay(parser.parse_args()), ensure_ascii=False, indent=2, sort_keys=True))
