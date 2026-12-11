"""Locate S0 source inputs without importing any framework or plugin module."""
import importlib.metadata as metadata
import json
from pathlib import Path
import sys
import sysconfig


def discover(image_id,repo_digest):
    bases={Path(p).resolve() for p in sys.path if p and Path(p).is_dir()}
    bases.add(Path(sysconfig.get_path('purelib')).resolve())
    bases.update((Path('/vllm-workspace/vllm'),Path('/vllm-workspace/vllm-ascend')))
    packages={'vllm','vllm_ascend','torch','torch_npu','transformers'}
    plugins=[]
    for group in ('vllm.general_plugins','vllm.platform_plugins','vllm.stat_logger_plugins'):
        for entry in metadata.entry_points(group=group):
            package=entry.value.split(':',1)[0].split('.',1)[0]
            packages.add(package);plugins.append(dict(group=group,name=entry.name,value=entry.value))
    roots=[];missing=[]
    for package in sorted(packages):
        found={(base/package).resolve() for base in bases if (base/package).is_dir()}
        if not found:
            missing.append(dict(package=package,reason='SOURCE_DIRECTORY_NOT_FOUND'));continue
        assert len(found)==1,'AMBIGUOUS_PACKAGE_ROOT:'+package
        roots.append(dict(name=package,path=str(found.pop()),kind='python'))
    assert {'vllm','vllm_ascend','torch','torch_npu','transformers'}<={r['name'] for r in roots},'CORE_SOURCE_MISSING'
    cann=Path('/usr/local/Ascend')
    header_roots=set()
    for pattern in ('*/include','*/*/include','*/*/opp/built-in/op_api/include','*/opp/built-in/op_api/include'):
        header_roots.update(p.resolve() for p in cann.glob(pattern) if p.is_dir())
    from framework_image_extract import SUFFIXES
    concrete={root for root in header_roots if any(p.is_file() and not p.is_symlink()
              and p.suffix.lower() in SUFFIXES for p in root.rglob('*'))}
    aliases=[]
    for index,path in enumerate(sorted(concrete)):
        roots.append(dict(name='cann_headers_'+str(index),path=str(path),kind='headers'))
    for root in sorted(header_roots-concrete):
        links=[p for p in root.rglob('*') if p.is_symlink()]
        covered=bool(links) and all(any(p.resolve().is_relative_to(r) for r in concrete) for p in links)
        aliases.append(dict(path=str(root),targets=[str(p.resolve()) for p in links],
            status='CAPTURED_UNDER_CONCRETE_ROOT' if covered else 'EMPTY_OR_UNRESOLVED_ROOT'))
        if not covered:missing.append(dict(component='CANN',path=str(root),reason='EMPTY_OR_UNRESOLVED_ROOT'))
    if not header_roots:missing.append(dict(component='CANN',reason='HEADERS_NOT_FOUND'))
    operator_roots=set()
    for pattern in ('*/opp/built-in/op_impl/ai_core/tbe/config',
                    '*/opp/built-in/op_impl/ai_core/tbe/op_info_cfg',
                    '*/opp/built-in/op_impl/cpu/config',
                    '*/opp/built-in/op_impl/aicpu/config'):
        operator_roots.update(p.resolve() for p in cann.glob(pattern) if p.is_dir())
    for index,path in enumerate(sorted(operator_roots)):
        roots.append(dict(name='cann_operator_metadata_'+str(index),path=str(path),kind='operator_metadata'))
    if not operator_roots:missing.append(dict(component='CANN',reason='OPERATOR_METADATA_NOT_FOUND'))
    symbol_files=set()
    for root in [Path(r['path']) for r in roots if r['name'] in ('torch_npu','torch')]:
        for name in ('libtorch_npu.so','libtorch_cpu.so'):
            symbol_files.update(str(p.resolve()) for p in root.rglob(name))
    for pattern in ('*/*/lib64/libopapi.so','*/*/lib64/libascendcl.so','*/lib64/libopapi.so','*/lib64/libascendcl.so'):
        symbol_files.update(str(p.resolve()) for p in cann.glob(pattern) if p.is_file())
    return dict(schema='dcat.framework-extraction.v1',image_id=image_id,repo_digest=repo_digest,
        max_file_bytes=64*1024**2,max_total_bytes=2*1024**3,roots=roots,
        symbol_files=sorted(symbol_files),plugins=plugins,missing=missing,aliases=aliases,
        scope='Python/framework headers and selected dynamic symbols; no import or device execution')


if __name__=='__main__':
    plan=discover(sys.argv[1],sys.argv[2])
    Path(sys.argv[3]).write_text(json.dumps(plan,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(roots=len(plan['roots']),symbols=len(plan['symbol_files']),missing=plan['missing'])))
