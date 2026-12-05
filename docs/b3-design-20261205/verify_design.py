"""Read-only design integrity audit; no product import, network, or NPU access."""
import hashlib
import json
from pathlib import Path


def verify():
    folder = Path(__file__).resolve().parent
    repo = folder.parent.parent
    load = lambda p: json.loads(p.read_bytes())
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    baseline = load(repo / 'docs/worker_core_v1/q38_a2_full_20261201/environment-applicability-49.json')['rows']
    proposed = load(folder / 'variants.json')['rows']
    assert len(proposed) == 49
    assert len({r['mechanism'] for r in proposed}) == 49
    assert {r['mechanism'] for r in proposed} == {r['mechanism'] for r in baseline}
    required = ('target', 'primitive', 'b2_implementation', 'b3_fixed_parameters',
                'b3_scope', 'expected_effect', 'semantic_relation', 'short_request_limit')
    paths = set()
    for row in proposed:
        assert all(row[key] for key in required), row['mechanism']
        assert row['status'] == 'DESIGN_ONLY_NOT_IMPLEMENTED_OR_VALIDATED'
        for path, digest in row['source_sha256'].items():
            assert sha(repo / path) == digest, path
            paths.add(path)
    sources = load(folder / 'source-manifest.json')
    reviewed = 0
    for source in sources['repositories']:
        assert len(source['commit']) == 40 and source['git_status'] == ''
        for file in source['reviewed_files']:
            assert sha(Path(source['local_path']) / file['path']) == file['sha256']
            assert '/blob/' in file['url'] and len(file['git_blob']) == 40
            reviewed += 1
    names = ('README.md', 'research.md', 'source-links.md', 'source-manifest.json',
             'design.md', 'variants.md', 'variants.json', 'pilot.md')
    return dict(status='DESIGN_INTEGRITY_PASSED', variants=49,
                baseline_set_exact=True, local_source_paths_verified=len(paths),
                upstream_repositories=4, upstream_reviewed_files=reviewed,
                files_sha256={name: sha(folder / name) for name in names},
                upstream_tests_run=False, product_tests_run=False, npu_access=False,
                interpretation='资料完整性核验；不是实现、性能或资格验收')


if __name__ == '__main__':
    print(json.dumps(verify(), ensure_ascii=False, indent=2))
