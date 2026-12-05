"""Explicit SSH transport; server commands are Python sent on stdin."""
import json
import subprocess


def remote(code):
    compile(code, '<b3-remote>', 'exec')
    result = subprocess.run(['ssh', 'npu-dual', '/root/miniconda3/bin/python', '-S', '-'],
                            input=code.encode(), capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors='replace'))
    return json.loads(result.stdout)


if __name__ == '__main__':
    import sys
    from pathlib import Path
    print(json.dumps(remote(Path(sys.argv[1]).read_text(encoding='utf-8-sig')), ensure_ascii=False))
