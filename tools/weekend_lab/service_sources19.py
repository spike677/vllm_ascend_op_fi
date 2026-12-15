"""Read exact API and control-flow signatures from the three verified source archives."""
from pathlib import Path
import ast
import tarfile

from q4_compare19 import folder, sha, O, read, check, pack, digest

NAMES=['vllm/v1/'+n+'.py' for n in ('engine/async_llm','engine/core','engine/core_client',
             'core/sched/scheduler','core/kv_cache_manager','core/block_pool')]+['vllm/config/vllm.py','vllm/entrypoints/serve/dev/cache/api_router.py',
     'vllm/entrypoints/rl/online/api_router.py']
FEATURES={'pause_generation','pause_scheduler','_finish_pause','_pause_complete','has_work',
    'step_with_batch_queue','resume_scheduler','resume_generation','reset_prefix_cache',
    'reset_prefix_cache_async','_reset_caches','_reject_add_while_paused','pause_scheduler_async',
    'pause_generation_async','resume_scheduler_async','get_num_unfinished_requests'}
TOKENS=('batch_queue','has_requests','PAUSED_NEW','reset_running_requests','reset_connector',
        'synchronize_device','reject_new_requests','pause_generation_async','pause_scheduler_async',
        'reset_prefix_cache','num_used_blocks','pending_pause','async_scheduling','reset_external','bool(success)')


def scan(path):
    files={}
    m=read(path.with_name('manifest.json'))
    check(digest(path)==m['archive_sha256'],'ARCHIVE_SHA')
    with tarfile.open(path,'r|gz') as tar:
        for item in tar:
            if item.name not in NAMES:continue
            code=tar.extractfile(item).read()
            check(sha(code)==m['files'][item.name]['sha256'],'FILE_SHA')
            lines=code.decode().splitlines()
            entry=files[item.name]=dict(sha256=sha(code),methods=[])
            tree=ast.parse(code)
            for cls in [tree,*tree.body]:
                if not isinstance(cls,(ast.ClassDef,ast.Module)):continue
                for f in cls.body:
                    if not isinstance(f,(ast.FunctionDef,ast.AsyncFunctionDef)):continue
                    actual=[(i,l) for i,l in enumerate(lines[f.lineno-1:f.end_lineno],f.lineno)
                             if not l.lstrip().startswith('#')]
                    if f.name not in FEATURES and not (item.name==NAMES[6] and
                        any('async_scheduling' in l for _,l in actual)):continue
                    hits={s:[i for i,l in actual if s in l] for s in TOKENS}
                    entry['methods'].append(dict(name=getattr(cls,'name','module')+'.'+f.name,entry=f.lineno,
                       end=f.end_lineno,params=ast.unparse(f.args),
                       landmarks={k:v for k,v in hits.items() if v}))
    check(set(files)==set(NAMES),'COVERAGE')
    methods=[e for c in files.values() for e in c['methods']]
    pause,=[e for e in files[NAMES[0]]['methods'] if e['name'].endswith('.pause_generation')]
    new='pause_generation_async' in pause['landmarks']
    check(new!=('pause_scheduler_async' in pause['landmarks']),'REVIEW_ASYNC_LLM')
    for k in ('_finish_pause','has_work','_pause_complete','reset_prefix_cache','step_with_batch_queue'):
        check(any(e['name'].endswith('.'+k) for e in methods),'MISSING_'+k)
    return dict(archive_sha256=m['archive_sha256'],image_id=m['image_id'],source=files,
        public_wait_path='pause_generation_async' if new else 'pause_scheduler_async',
        effective_async_scheduling=None,drain_verified=False,cache_reuse_verified=False,
        qualification_granted=False,devices_used=False)


def review(target):
    if target=='v41-a3':
        path=Path('D:/CodexArchives/framework-images/v0.32.0rc1-a3-ceeb43a7cc17/s0-r1/output/capture/sources.tar.gz')
        image=read(O/'field18/release.json')['models']['v41']['image']
    else:
        zone=target.split('-')[1]
        path=folder(zone,'r1')/'capture/sources.tar.gz'
        image=read(O/'review19/qwen4-profiles.json')['profiles'][zone]['reference_image_id']
    found=scan(path)
    check(found['image_id']==image,'TARGET_ID')
    dst=O/'upgrade19'/('service-'+target+'.json')
    dst.write_bytes(pack(found))
    print(target,found['image_id'][:19],found['public_wait_path'],len(found['source']))


if __name__=='__main__':
    import sys
    for t in sys.argv[1:] or ['q4-a2','q4-a3','v41-a3']:
        check(t in ('q4-a2','q4-a3','v41-a3'),'TARGET')
        review(t)
