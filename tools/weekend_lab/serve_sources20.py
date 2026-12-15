"""Index only the archived launcher, plugin and worker edges. Never import model code."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

from q4_preflight19 import O, check
from q4_compare19 import pack

TARGETS = {'q4-a2':'qwen4-35b-a3b-79911ba10303', 'q4-a3':'qwen4-35b-a3b-a3-dfbfd027e5f8',
           'v41-a2':'v0.32.0rc1-2bb711fb505c', 'v41-a3':'v0.32.0rc1-a3-ceeb43a7cc17'}
PATHS = {'vllm/'+x+'.py' for x in ('plugins/__init__','entrypoints/cli/main','entrypoints/cli/serve',
    'entrypoints/openai/api_server','entrypoints/openai/cli_args','entrypoints/launchers/app',
    'entrypoints/launchers/api_server/entry','entrypoints/launchers/api_server/app_state',
    'entrypoints/launchers/launcher','entrypoints/openai/server_utils','entrypoints/launcher',
    'v1/engine/core','v1/engine/core_client','v1/worker/worker_base','worker/worker_base',
    'engine/arg_utils','v1/engine/async_llm','config/parallel','config/vllm','entrypoints/utils',
    'entrypoints/serve/middleware/register','entrypoints/launchers/utils/server_utils',
    'entrypoints/serve/utils/serving','entrypoints/serve/utils/server_utils')}
ANCHORS = ('load_general_plugins(', 'vllm.general_plugins','def run_headless(', 'worker_extension_cls',
           'middleware_stack','add_middleware(', 'await init_app_state(', 'def lifespan(', 'state.engine_client',
           'def build_and_serve(', 'def build_app(', 'class EngineCoreProc(', 'def build_async_engine_client')


def collect(root, dest):
    results = {}
    for tag, relative in TARGETS.items():
        manifest, = (root/relative).rglob('capture/manifest.json')
        meta = json.loads(manifest.read_bytes())
        check(meta['repo_digest'][7:19]==relative[-12:], tag)
        needed = set(meta['files']) & PATHS
        files = {}
        with tarfile.open(manifest.with_name('sources.tar.gz'),'r|gz') as archive:
            for f in archive:
                if f.name not in needed:
                    continue
                raw = archive.extractfile(f).read()
                h = hashlib.sha256(raw).hexdigest()
                check(h==meta['files'][f.name]['sha256'] and f.name not in files, f.name)
                target = dest/tag/f.name
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(raw)
                lines = raw.decode().splitlines()
                files[f.name] = dict(sha256=h, lines={k:[i for i,line in enumerate(lines,1) if k in line]
                                                       for k in ANCHORS if k in raw.decode()})
        check(files.keys()==needed, 'MISSING_SOURCE')
        results[tag] = dict(image=meta['image_id'],manifest=meta['repo_digest'],files=files,
                            evidence='source-only',qualification_granted=False)
        print(tag,len(files))
    (O/'service20/native-sources.json').write_bytes(pack(results))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    parser.add_argument('scratch',type=Path)
    args=parser.parse_args()
    collect(args.archive,args.scratch)
