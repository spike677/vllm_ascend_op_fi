"""Compare installed metadata with the rc1 baseline, without opening devices.

Reads installed package bytes and system metadata: no torch import, dlopen,
subprocess, model access, device ioctl, installation, or environment mutation.
Unknown/missing/conflicting fields fail closed. A match is not qualification.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from dcatpfi_tools.frozen_identity import installed_content, content_identity
PACKAGES = ('torch','torch_npu','vllm','vllm_ascend')


def version_file(path, field):
    try:
        text = path.read_text(encoding='utf-8', errors='strict')
    except (OSError, UnicodeError) as exc:
        return None, f'{path}: {type(exc).__name__}'
    # Exact keys only; compatible_version/package_version are not actual versions.
    values = re.findall(r'^\s*' + re.escape(field) + r'\s*=\s*([^\r\n]+)', text, re.M | re.I)
    values = {v.strip().strip('"\'') for v in values}
    if len(values) != 1:
        return None, f'{path}: missing or conflicting {field}'
    return values.pop(), str(path)


def cann_version(explicit):
    if explicit:
        return version_file(Path(explicit), 'version')
    active = os.environ.get('ASCEND_HOME_PATH') or os.environ.get('ASCEND_TOOLKIT_HOME')
    roots = [Path(active)] if active else [Path('/usr/local/Ascend/ascend-toolkit/latest'), Path('/usr/local/Ascend/cann')]
    files = set()
    for root in roots:
        for rel in ('ascend_toolkit_install.info', 'aarch64-linux/ascend_toolkit_install.info',
                    'x86_64-linux/ascend_toolkit_install.info', 'version.info',
                    'aarch64-linux/version.info', 'x86_64-linux/version.info'):
            p = root / rel
            if p.is_file():
                files.add(p.resolve())
    records = [version_file(p, 'version') for p in sorted(files)]
    values = {value for value, _ in records if value is not None}
    if len(values) != 1 or not records or any(v is None for v, _ in records):
        return None, 'CANN version unknown/conflicting; pass --cann-version-file for the active installation: ' + '; '.join(s for _, s in records)
    return values.pop(), '; '.join(s for _, s in records)


def installed_version(name):
    try:
        # Distribution metadata avoids importing torch_npu/vLLM and their plugins.
        return importlib.metadata.version(name), 'Python distribution metadata: ' + name
    except importlib.metadata.PackageNotFoundError:
        return None, 'Missing distribution: ' + name


def collect(args, expected):
    actual = {'architecture': (platform.machine(), 'platform.machine')}
    actual['driver'] = version_file(Path(args.driver_version_file), 'Version')
    actual['firmware'] = version_file(Path(args.firmware_version_file), 'Version')
    actual['CANN'] = cann_version(args.cann_version_file)
    actual['package_content'] = installed_content(PACKAGES)
    for key in PACKAGES:
        actual[key] = installed_version(key.replace('_', '-'))
    native = Path(args.native_dir) if args.native_dir else Path(args.requirements).resolve().parent / 'native'
    for name in expected['native_sha256']:
        p = native / name
        try:
            with p.open('rb') as stream:
                h = hashlib.sha256()
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    h.update(chunk)
            actual['native.' + name] = (h.hexdigest(), str(p))
        except OSError as exc:
            actual['native.' + name] = (None, f'{p}: {type(exc).__name__}')
    return actual


def compare(expected, actual):
    targets = {k: expected[k] for k in ('architecture', 'driver', 'firmware', 'CANN')}
    targets.update({'native.' + k: v for k, v in expected['native_sha256'].items()})
    rows = []
    for key, value in targets.items():
        observed, source = actual.get(key, (None, 'not collected'))
        rows.append(dict(field=key, expected=value, actual=observed, source=source,
                         status='UNKNOWN' if observed is None else 'MATCH' if observed == value else 'MISMATCH'))
    wanted=expected.get('package_content',{})
    found=actual.get('package_content',{})
    result=content_identity(wanted,found,required=PACKAGES,
                            versions={k:actual.get(k,(None,))[0] for k in PACKAGES})
    rows.append(dict(field='package_content',expected=wanted,actual=found,
                     status=result['state'],source='RECORD + SHA256',details=result))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description='只读元数据预检；未知项或差异项返回1，不授予兼容资格。')
    parser.add_argument('--requirements', default=str(Path(__file__).resolve().parent.parent / 'runtime-requirements.json'))
    parser.add_argument('--native-dir', help='待部署Native库目录；默认代码包native目录')
    parser.add_argument('--driver-version-file', default='/usr/local/Ascend/driver/version.info')
    parser.add_argument('--firmware-version-file', default='/usr/local/Ascend/firmware/version.info')
    parser.add_argument('--cann-version-file', help='当前实际启用CANN的安装版本文件，不接受手填版本号')
    parser.add_argument('--json', action='store_true', help='JSON输出到stdout，可由调用者重定向保存')
    parser.add_argument('--package-content', help='独立交付的可信软件包内容散列文件')
    args = parser.parse_args(argv)
    try:
        expected = json.loads(Path(args.requirements).read_text(encoding='utf-8'))
        if args.package_content:
            expected['package_content']=json.loads(Path(args.package_content).read_bytes())['package_content']
            if not isinstance(expected['package_content'],dict):raise ValueError('PACKAGE_CONTENT_MAP')
        rows = compare(expected, collect(args, expected))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps(dict(status='ERROR', reason=str(exc)), ensure_ascii=False))
        return 2
    good = all(row['status'] == 'MATCH' for row in rows)
    result = dict(status='MATCH' if good else 'NOT_MATCHED', checks=rows,
                  scope='installed metadata and file bytes only', devices_opened=False,
                  compatibility_proven=False, model_tp_eager_verified=False,
                  source_guards_verified=False,
                  note='一致不等于兼容通过；仍需实际源码、模型、TP2/eager、消费和恢复验收。')
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print('环境预检：' + ('一致（元数据与文件）' if good else '不一致或有未取得项'))
        for row in rows:
            label = {'MATCH': '一致', 'MISMATCH': '不一致', 'PENDING':'内容待核', 'UNKNOWN': '未取得'}[row['status']]
            print(f"{row['field']}: {label}; 实际={row['actual']}; 预期={row['expected']}")
            if row['status'] != 'MATCH':
                print('  来源：' + row['source'])
        print(result['note'])
    return 0 if good else 1


if __name__ == '__main__':
    sys.exit(main())
