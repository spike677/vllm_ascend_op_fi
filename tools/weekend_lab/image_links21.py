"""Resolve the out-of-root links mentioned in the first native inventory.

Read only published CANN headers and the relevant tiling library links.
"""
import hashlib
import json
import os
from pathlib import Path

def inspect():
    if list(Path('/dev').glob('davinci*')):
        raise RuntimeError('DEVICE_PRESENT')
    root = Path('/usr/local/Ascend/ascend-toolkit/latest').resolve(strict=True)
    include = (root/'include/hccl').resolve(strict=True)
    links = list(include.glob('hcomm*.h'))
    links.append(Path('/vllm-workspace/vllm-ascend/csrc/build/compat/liboptiling.so'))
    facts = {}
    for path in sorted(links):
        if not path.is_symlink():
            continue
        name = str(path)
        facts[name] = dict(link=os.readlink(path))
        try:
            dest = path.resolve(strict=True)
        except FileNotFoundError:
            facts[name]['state'] = 'dangling'
            continue
        if not dest.is_file() or not dest.is_relative_to(root):
            facts[name]['state'] = 'outside_header_scope'
            continue
        facts[name].update(state='verified', target=str(dest),
                           sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
    print(json.dumps(dict(links=facts, devices_used=False, qualification_granted=False),
                     sort_keys=True))

if __name__ == '__main__':
    inspect()
