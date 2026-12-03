"""Frozen blue screenshot launcher; an explicit owner confirmation is required."""
import argparse, hashlib, json, shutil, subprocess, sys, time
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--owner-confirmed', action='store_true')
    p.add_argument('--check-only', action='store_true')
    a = p.parse_args()
    root = Path(__file__).resolve().parent
    manifest = json.loads((root.parent / 'demo-freeze-20261203.json').read_bytes())
    for row in manifest['files']:
        path = root.parent / row['path']
        if not path.resolve().is_relative_to(root.parent):
            raise ValueError('DEMO_PATH_ESCAPE')
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError('DEMO_FROZEN_BYTES_CHANGED:' + row['path'])
    if a.check_only:
        print('FROZEN_DEMO_BYTES_VERIFIED; service not started')
        return
    if not a.owner_confirmed:
        raise SystemExit('OWNER_CONFIRMATION_REQUIRED; tonight do not start')
    check = "import shutil; f=shutil.disk_usage('/home').free; print(f); assert f >= 15*1024**3, 'HOME_FREE_BELOW_15_GIB'"
    subprocess.run(['ssh', 'npu-dual', '/root/miniconda3/bin/python', '-S', '-'],
                   input=check, text=True, check=True)
    output = root / 'runs' / str(time.time_ns())
    output.mkdir(parents=True)
    for name in ('input.tar.gz', 'prepare.json'):
        shutil.copyfile(root / name, output / name)
    subprocess.run([sys.executable, str(root / 'start_b1.py'), '--output', str(output),
                    '--p5b-review', str(root / 'p5b-review.json'),
                    '--demo-review', str(root / 'p5b1-review.json')], check=True)
    print('Read launch.json for the actual root; wait for evidence/owner-demo-ready.json.')


if __name__ == '__main__':
    main()
