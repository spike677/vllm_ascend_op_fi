"""Read-only design integrity audit; no product import, network, or NPU access."""
import hashlib
import json
import re
import subprocess
from pathlib import Path
from render_variants import render


def verify():
    folder = Path(__file__).resolve().parent
    repo = folder.parent.parent
    load = lambda p: json.loads(p.read_bytes())
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    baseline = load(repo / 'docs/worker_core_v1/q38_a2_full_20261201/environment-applicability-49.json')['rows']
    proposed_doc = load(folder / 'variants.json')
    proposed = proposed_doc['rows']
    assert len(proposed) == 49
    assert len({r['mechanism'] for r in proposed}) == 49
    assert {r['mechanism'] for r in proposed} == {r['mechanism'] for r in baseline}
    assert proposed_doc['implementation_authorized'] is True
    assert proposed_doc['npu_authorized'] is True
    required = ('target', 'primitive', 'b2_implementation', 'b3_fixed_parameters',
                'b3_scope', 'expected_effect', 'semantic_relation', 'short_request_limit',
                'b3_name', 'library_coverage', 'strengthening', 'resource_budget_per_rank',
                'snapshot_formula_per_rank', 'scope_policy')
    paths = set()
    recipes = {}
    for row in proposed:
        assert all(row[key] for key in required), row['mechanism']
        assert row['status'] == 'APPROVED_DESIGN_PILOT_PREPARATION_NO_DEVICE_VALIDATION'
        assert re.fullmatch(r'b3\.row\d+\.[a-z_]+(?:\.[a-z_]+)?', row['b3_name']), row['b3_name']
        assert not re.search(r'half|mantissa\d|int\d|fp\d|variance_.*\d|bits\d', row['b3_name'])
        assert row['snapshot_bytes_per_rank'] is None
        assert row['measured_inject_seconds'] is None
        assert row['inject_estimate_measured'] is False
        assert row['b2_identity_policy'] == 'HISTORICAL_ONLY_NO_ALIAS_OR_QUALIFICATION_INHERITANCE'
        assert all(1 <= c['row'] <= 41 for c in row['library_coverage'])
        budget = row['resource_budget_per_rank']
        assert budget['snapshot_cap_mib'] == (0 if row['resource_class'] == 'E' else 1024 if row['resource_class'] in ('W', 'K') else 64)
        assert budget['workspace_cap_mib'] == 256 and budget['basis'] and budget['inject_seconds']
        recipe = {k: row[k] for k in ('primitive', 'b3_fixed_parameters', 'b3_scope',
                                      'resource_class', 'snapshot_formula_per_rank')}
        if row['b3_name'] in recipes:
            assert recipe == recipes[row['b3_name']], row['b3_name']
        recipes[row['b3_name']] = recipe
        for path, digest in row['source_sha256'].items():
            assert sha(repo / path) == digest, path
            paths.add(path)
    assert len(recipes) == proposed_doc['proposed_b3_recipe_count'] == 47
    assert (folder/'variants.md').read_text(encoding='utf8') == render(folder)
    product_paths = ('dcatpfi_tools', 'fault_injection', 'src', 'optional_effect')
    subprocess.run(['git', 'diff', '--exit-code', '--diff-filter=CDMRTUXB', proposed_doc['baseline_commit'], '--',
                    *product_paths], cwd=repo, check=True, capture_output=True)
    # New B.3 modules are authorized; every existing B.2 product file remains
    # byte-identical. Check untracked additions too, rather than hiding them.
    allowed = ('fault_injection/b3/', 'dcatpfi_tools/b3_',
               'src/demoncat/runtime/vllm_ascend/worker_extension/b3_')
    pending = subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=all',
                                        '--', *product_paths], cwd=repo, text=True).splitlines()
    assert all(line[:2] in ('??', 'A ', 'AM', ' M') and line[3:].startswith(allowed) for line in pending), pending
    sources = load(folder / 'source-manifest.json')
    reviewed = 0
    for source in sources['repositories']:
        assert len(source['commit']) == 40 and source['git_status'] == ''
        for file in source['reviewed_files']:
            assert sha(Path(source['local_path']) / file['path']) == file['sha256']
            assert '/blob/' in file['url'] and len(file['git_blob']) == 40
            reviewed += 1
    names = ('README.md', 'research.md', 'source-links.md', 'source-manifest.json',
             'design.md', 'variants.md', 'variants.json', 'pilot.md', 'scope-policy.md',
             'revision-20261205.md', 'render_variants.py', 'verify_design.py')
    return dict(status='DESIGN_INTEGRITY_PASSED', variants=49,
                proposed_recipes=len(recipes), parameter_free_names=True,
                unmeasured_values_null=True, rendered_table_matches_json=True,
                baseline_set_exact=True, local_source_paths_verified=len(paths),
                existing_b2_product_files_unchanged_vs_baseline=proposed_doc['baseline_commit'],
                new_b3_product_paths_allowed=list(allowed),
                upstream_repositories=4, upstream_reviewed_files=reviewed,
                files_sha256={name: sha(folder / name) for name in names},
                upstream_tests_run=False, product_tests_run=False, npu_access=False,
                interpretation='资料完整性核验；不是实现、性能或资格验收')


if __name__ == '__main__':
    print(json.dumps(verify(), ensure_ascii=False, indent=2))
