"""Independent local replay of a closed window's SHA-pinned original archive."""
import argparse
import hashlib
import json
import os
import tarfile
from pathlib import Path
from review_range import review


def replay(archive, expected_sha256, destination):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError('WINDOW_ARCHIVE_SHA_MISMATCH')
    root = destination.resolve()
    if os.name == 'nt':
        root = Path('\\\\?\\' + str(root))
    root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as package:
        members = package.getmembers()
        if not members or any(not m.isfile() or not (root / m.name).resolve().is_relative_to(root.resolve()) for m in members):
            raise ValueError('WINDOW_ARCHIVE_PATH_OR_TYPE_INVALID')
        prefixes = {Path(m.name).parts[0] for m in members}
        if len(prefixes) != 1:
            raise ValueError('WINDOW_ARCHIVE_SINGLE_ROOT_REQUIRED')
        package.extractall(root, filter='data')
    window = root / prefixes.pop()
    manifest = json.loads((window / 'originals-manifest.json').read_bytes())
    for name, expected in manifest.items():
        path = window / name
        if not path.resolve().is_relative_to(window.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('WINDOW_ORIGINAL_SHA_MISMATCH:' + name)
    meta = json.loads((window / 'window.json').read_bytes())
    if not meta.get('ended_at'):
        raise ValueError('WINDOW_NOT_CLOSED')
    items = []
    for path in sorted((window / 'service').glob('range-*/result.json')):
        item = review(path)
        item['source'] = '/home/dcat-overnight-20261203/' + window.name + '/' + path.relative_to(window).as_posix()
        items.append(item)
    return dict(schema='dcat.night.window.independent-review.v1', archive_sha256=expected_sha256,
                files_verified=len(manifest), window=meta, items=items, qualification_granted=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--sha256', required=True)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = replay(args.archive, args.sha256, args.destination)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print(json.dumps(dict(files=result['files_verified'], cases=len(result['items']),
                         issues=sum(r['review'] == 'ISSUES_RECORDED' for r in result['items']))))
