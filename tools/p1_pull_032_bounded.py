"""Fetch one pinned public image; stop before infringing the disk reserve."""
import datetime
import json
from pathlib import Path
import shutil
import subprocess
import time

IMAGE = 'quay.io/ascend/vllm-ascend@sha256:2bb711fb505c388b03107fa032d2964389229f3701dd3ea02ae7e2257db77d75'
EXPECTED = 'sha256:d5492ecfdb3071ff2d4bae3f849245014c54b63035d9eefb35243869461ddae1'
ROOT = Path('/home/dcat-q38-full-20261201/b3-pilot-minimal-r1-20261205/v11-contracts-20261207/p1-032-image')

def main():
    ROOT.mkdir(exist_ok=False)
    before = shutil.disk_usage('/home').free
    assert before >= 40 * 1024**3, ('PULL_SPACE_BUDGET_INSUFFICIENT', before)
    start = time.monotonic()
    reason = None
    with (ROOT/'pull.log').open('w') as log:
        proc = subprocess.Popen(['docker', 'pull', IMAGE], stdout=log, stderr=subprocess.STDOUT)
        while proc.poll() is None:
            free = shutil.disk_usage('/home').free
            state = dict(image=IMAGE, elapsed_seconds=time.monotonic()-start, free_bytes=free,
                         minimum_free_bytes=14*1024**3, no_devices=True, no_deletion=True)
            (ROOT/'state.json').write_text(json.dumps(state, indent=2)+'\n')
            if free < 14*1024**3 or time.monotonic()-start > 1800:
                reason = 'SPACE_RESERVE' if free < 14*1024**3 else 'PULL_TIMEOUT'
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill(); proc.wait(timeout=10)
                break
            time.sleep(5)
    receipt = dict(image=IMAGE, exit_code=proc.returncode, stop_reason=reason,
                   free_before=before, free_after=shutil.disk_usage('/home').free,
                   elapsed_seconds=time.monotonic()-start, devices_used=False,
                   completed_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
    if proc.returncode == 0:
        value = json.loads(subprocess.check_output(['docker', 'image', 'inspect', IMAGE]))[0]
        assert value['Id'] == EXPECTED, 'IMAGE_CONFIG_ID_MISMATCH'
        (ROOT/'image-inspect.json').write_text(json.dumps(value,indent=2)+'\n')
        receipt['config_id'] = value['Id']
        receipt['repo_digests'] = value['RepoDigests']
        receipt['image_size'] = value['Size']
    (ROOT/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt), flush=True)
    raise SystemExit(0 if proc.returncode == 0 else 1)

if __name__ == '__main__':
    main()
