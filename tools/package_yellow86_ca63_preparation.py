"""Prepare a reviewable delivery only after ca63 R1 and R2 independent PASS.

Does not upload, install, grant qualifications, tag, or switch LATEST.
"""
import hashlib
import json
import pathlib
import shutil
import tarfile
from tools.collect_ca63_regression_window import REPO, DOCS, CANDIDATE, SHA, read, write


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    receipts = {}
    for group in ('R1', 'R2'):
        receipt = read(DOCS / ('ca63-regression-' + group.lower() + '-receipt.json'))
        review = read(DOCS / receipt['review'])
        assert receipt['status'] == 'INDEPENDENTLY_PASSED' and review['status'] == 'PASSED'
        assert receipt['source_manifest_sha256'] == review['source_manifest_sha256'] == SHA
        assert digest(DOCS / receipt['review']) == receipt['review_sha256']
        receipts[group] = receipt
    assert sum(len(r['names']) for r in receipts.values()) == 29
    stage = REPO / '.codex-tmp/yellow86-ca63-final/yellow86-ca63'
    assert not stage.exists(), 'DELIVERY_BUILD_ALREADY_EXISTS'
    stage.mkdir(parents=True)
    for name in ('candidate', 'base-wheels', 'tools', 'references', 'validation'):
        (stage / name).mkdir()
    manifest = read(CANDIDATE / 'source-manifest.json')
    assert len(manifest) == 465 and digest(CANDIDATE / 'source-manifest.json') == SHA
    for name, value in manifest.items():
        source = CANDIDATE / 'extracted/source' / name
        assert digest(source) == value
        target = stage / 'candidate/source' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    for name in ('source-manifest.json', 'cpu.json', 'dcatpfi_b3_candidate-0.0.0.dev1-py3-none-any.whl'):
        shutil.copyfile(CANDIDATE / name, stage / 'candidate' / name)
    shutil.copyfile(CANDIDATE / 'input.tar.gz', stage / 'ca63-input.tar.gz')
    expected = {
        'demoncatpfi-0.4.0rc8-py3-none-any.whl': 'bd501c769f88b52910f0173efea769c3d2b714520f75c6cb08d6de66532000a8',
        'demoncat_worker_extension-0.3.0rc8-py3-none-any.whl': 'dcc451f4bd0dd49522bfbe9566a178a5cc8ddd16cabc53a105d920a9ef7b79b0',
        'demoncat_fault39_core-0.3.0rc8-py3-none-any.whl': 'd4d10a34601eaa562ed0e917bbcd084317ab68119a6fde6fe9c2b0dfb6bacbfd',
    }
    for name, value in expected.items():
        source = REPO / '.codex-tmp/yellow86-ca63-base-wheels' / name
        assert digest(source) == value
        shutil.copyfile(source, stage / 'base-wheels' / name)
    for name in ('yellow86_ca63_client.py', 'yellow86_ca63_model_preflight.py', 'yellow86_ca63_window.py'):
        shutil.copyfile(REPO / 'tools' / name, stage / 'tools' / name)
    for group, receipt in receipts.items():
        root = REPO / '.codex-tmp/r63' / group.lower() / receipt['window']
        assert digest(root / 'SHA256SUMS.json') == receipt['archive']['raw_manifest_sha256']
        records = read(root / 'c22-originals.json')
        for value in records.values():
            value['root'] = '<C22_ORIGINALS>/' + value['root'].split('/rc1-acceptance-20261206/')[-1]
        write(stage / 'references' / (group + '-c22.json'), records)
        summaries = {}
        raw_manifest = read(root / 'SHA256SUMS.json')
        for name in receipt['names']:
            path = root / 'items' / name.replace('.', '_') / 'review.json'
            assert digest(path) == raw_manifest[path.relative_to(root).as_posix()]
            summaries[name] = dict(raw_relative_path=path.relative_to(root).as_posix(),
                                  raw_sha256=digest(path), original=read(path))
        write(stage / 'references' / (group + '-ca63-comparisons.json'),
              dict(window=receipt['window'], raw_archive_sha256=receipt['archive']['sha256'],
                   raw_manifest_sha256=receipt['archive']['raw_manifest_sha256'], items=summaries,
                   note='Extracts for numerical comparison; not a replacement for complete sealed raw capture pages'))
        shutil.copyfile(DOCS / receipt['review'], stage / 'validation' / receipt['review'])
        shutil.copyfile(DOCS / ('ca63-regression-' + group.lower() + '-receipt.json'),
                        stage / 'validation' / (group + '-receipt.json'))
    for name in ('ca63-regression-no-device.json', 'ca21-ca63-contract-diff.json', 'ca21-ca63-contract-diff.md'):
        shutil.copyfile(DOCS / name, stage / 'validation' / name)
    (stage / 'README.md').write_text('# ca63 黄区准备包\n\n状态：等待负责人批准，不能据此自行安装或注入。'
        '候选代码与A2的ca63逐字节相同；辅助脚本在候选外。完整任务书随交付目录提供。'
        '本包不授予L3，不替换rc1或LATEST。\n', encoding='utf-8')
    sums = '\n'.join(digest(p) + '  ' + p.relative_to(stage).as_posix()
                     for p in sorted(stage.rglob('*')) if p.is_file()) + '\n'
    (stage / 'SHA256SUMS').write_bytes(sums.encode())
    destination = REPO / 'deliveries/v11-ca63-yellow86-preparation-20261208'
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / 'yellow86-ca63-preparation.tar.gz'
    assert not archive.exists(), 'EXISTING_DELIVERY_NOT_OVERWRITTEN'
    with tarfile.open(archive, 'w:gz', compresslevel=6) as package:
        package.add(stage, arcname='yellow86-ca63')
    data = dict(status='AWAITING_OWNER_APPROVAL_NOT_SENT_TO_YELLOW', candidate='ca63',
        source_commit='1aa0d59d5c585949a3f33d82b90e7861a00b3c19', source_manifest_sha256=SHA,
        wheel_sha256=digest(stage / 'candidate/dcatpfi_b3_candidate-0.0.0.dev1-py3-none-any.whl'),
        source_archive_sha256=digest(stage / 'ca63-input.tar.gz'),
        preparation_archive=archive.name, preparation_archive_sha256=digest(archive), bytes=archive.stat().st_size,
        base_wheels=expected, A2_windows=receipts, no_device='658/658',
        helper_validation='Offline preparation and refusal tests; not claimed as a Yellow NPU run',
        qualification_granted=False, tag_created=False, latest_changed=False)
    # Git normalizes ordinary text files to LF. Emit delivery metadata in LF
    # before computing its hash, unlike archived original evidence bytes.
    (destination / 'DELIVERY.json').write_bytes((json.dumps(data, ensure_ascii=False, indent=2) + '\n').encode('utf-8'))
    taskbook = DOCS / 'yellow86-ca63-execution-taskbook.md'
    text = taskbook.read_text(encoding='utf-8').replace('（准备稿，待负责人批准）', '（待负责人批准，未发送黄区）')
    text = text.replace('本文件尚未批准执行。R1/R2 的 A2 独立复核、交付包 SHA 和批准版本将在提交审批时补齐。',
        f"R1 21/21、R2 8/8 已在同一ca63候选独立复核通过。准备包SHA256为 `{data['preparation_archive_sha256']}`，{data['bytes']}字节。本文件尚未批准执行。")
    taskbook.write_text(text, encoding='utf-8')
    (destination / taskbook.name).write_bytes(text.encode('utf-8'))
    (destination / 'SHA256SUMS').write_bytes(('\n'.join(digest(p) + '  ' + p.name for p in
        (archive, destination / 'DELIVERY.json', destination / taskbook.name)) + '\n').encode())
    print(json.dumps({k: v for k, v in data.items() if k not in ('A2_windows', 'base_wheels')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
