"""Read-only checkpoint polling; never starts, retries or repairs NPU tests."""
import argparse
import json
import pathlib
import re
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('window')
    args = parser.parse_args()
    assert re.fullmatch(r'ca63-regression-[a-z0-9-]+', args.window)
    repo = pathlib.Path(__file__).resolve().parents[1]
    path = repo / '.codex-tmp/ca63-regression-current-state.json'
    remote = 'npu-dual:/home/dcat-q38-full-20261201/b3-pilot-minimal-r1-20261205/v11-contracts-20261207/' + args.window + '/state.json'
    failures = 0
    while True:
        read = subprocess.run(['scp', remote, str(path)], capture_output=True, timeout=30)
        if read.returncode:
            failures += 1
            print(json.dumps(dict(status='CHECKPOINT_READ_FAILED', consecutive=failures,
                                  error=read.stderr.decode(errors='replace'))), flush=True)
            if failures >= 3:
                raise SystemExit(2)
        else:
            failures = 0
            raw = json.loads(path.read_bytes())
            if raw.get('source_manifest_sha256'):
                sync = subprocess.run([sys.executable, '-X', 'utf8', str(repo / 'tools/sync_ca63_regression_state.py'), str(path)],
                                      cwd=repo, capture_output=True, timeout=15)
                assert sync.returncode == 0, sync.stderr.decode(errors='replace')
                value = json.loads(sync.stdout)
                value.update(case=raw.get('case'), seconds=raw['elapsed_seconds'])
                print(json.dumps(value, ensure_ascii=False), flush=True)
            else:
                print(json.dumps(dict(window=args.window, status=raw['status'])), flush=True)
            if raw.get('window_closed'):
                return
        time.sleep(45)


if __name__ == '__main__':
    main()
