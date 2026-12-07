"""Create/verify a development native bundle without importing device code."""
import hashlib,json,pathlib,zipfile

def sha(raw):return hashlib.sha256(raw).hexdigest()

def verify(path):
    with zipfile.ZipFile(path) as archive:
        names=archive.namelist()
        if len(names)!=len(set(names)):raise ValueError('BUNDLE_DUPLICATE_ENTRY')
        for name in names:
            p=pathlib.PurePosixPath(name)
            if p.is_absolute() or '..' in p.parts or '\\' in name or ':' in name:
                raise ValueError('BUNDLE_PATH_INVALID')
        manifest=json.loads(archive.read('SHA256SUMS.json'))
        if set(manifest)!=set(names)-{'SHA256SUMS.json'}:raise ValueError('BUNDLE_FILE_SET')
        for name,expected in manifest.items():
            raw=archive.read(name)
            if sha(raw)!=expected:raise ValueError('BUNDLE_BYTES_MISMATCH:'+name)
        environment=json.loads(archive.read('environment.json'))
        if environment['npu_verified'] or environment['qualification_granted']:raise ValueError('BUNDLE_OVERSTATED_SCOPE')
        for name,expected in environment['libraries'].items():
            raw=archive.read('native/'+name)
            if sha(raw)!=expected or raw[:6]!=b'\x7fELF\x02\x01' or int.from_bytes(raw[18:20],'little')!=183:
                raise ValueError('BUNDLE_LIBRARY_IDENTITY')
    return dict(status='INDEPENDENT_ARCHIVE_VERIFIED',files=len(names),zip_sha256=sha(pathlib.Path(path).read_bytes()),
                npu_verified=False,qualification_granted=False)

def build(repo,libraries,output):
    repo,libraries,output=map(pathlib.Path,(repo,libraries,output))
    original=repo/'docs/v1.1-20261206/native030';fresh=repo/'docs/v1.1-20261206/m-native030'
    record=json.loads((original/'build.json').read_bytes());dep=json.loads((fresh/'dependencies.json').read_bytes())
    image=json.loads((original/'controller-state.json').read_bytes())
    if record['status']!='COMPILE_AND_NO_DEVICE_CHECK_PASSED' or dep['status']!='NO_DEVICE_DEPENDENCIES_RESOLVED':
        raise ValueError('NATIVE_PREREQUISITE_NOT_PASSED')
    files={}
    for name,expected in record['artifacts'].items():
        raw=(libraries/name).read_bytes()
        if sha(raw)!=expected:raise ValueError('LIBRARY_IDENTITY_CHANGED')
        row=next(r for r in dep['libraries'] if r['name']==name)
        if row['sha256']!=expected or row['functions_called']:raise ValueError('DEPENDENCY_IDENTITY_CHANGED')
        files['native/'+name]=raw
    source_map={'src/postwrite/postwrite.cpp':'fault_injection/native_adapters/postwrite/postwrite.cpp',
      'src/postwrite/postwrite.h':'fault_injection/native_adapters/postwrite/postwrite.h',
      'src/postwrite/test_bound_addresses.cpp':'fault_injection/native_adapters/postwrite/test_bound_addresses.cpp',
      'src/hccl_quant.cpp':'fault_injection/b3/hccl_quant.cpp'}
    pinned=json.loads((original/'source-manifest.json').read_bytes())
    for name,path in source_map.items():
        raw=(repo/path).read_bytes()
        if sha(raw)!=pinned[name]:raise ValueError('BUILD_SOURCE_CHANGED:'+name)
        files[name]=raw
    for base,names in ((original,('build.json','source-manifest.json','image-inspect.json','controller-state.json','container-review.json')),
                       (fresh,('plan.json','dependencies.json','container-review.json'))):
        for name in names:files[('build/' if base==original else 'dependencies/')+name]=(base/name).read_bytes()
    for name in ('native030_build.py','native_dependency_check.py','native_environment_bundle.py'):
        files['tools/'+name]=(repo/'experiments/v11_20261206'/name).read_bytes()
    env=dict(schema='dcat.native-environment.v1',status='DEVELOPMENT_NO_DEVICE_ONLY',architecture='aarch64',cann='9.2.1',
        image=image['image'],image_id=image['image_id'],libraries=record['artifacts'],
        dependent_capabilities=['projection.input_buffer_swap','attention.destination_misdirect','kv.tail_corruption','comm.allreduce_quant.native'],
        abi_evidence=['src/postwrite/postwrite.h','src/hccl_quant.cpp','dependencies/dependencies.json'],
        yellow_image_equivalence=False,npu_verified=False,qualification_granted=False)
    files['environment.json']=(json.dumps(env,indent=2)+'\n').encode()
    files['README.md']=('''# Native 环境组合包（开发）

两个库按 environment.json 的标准 A3 镜像和 CANN 9.2.1 构建。build/ 保存原构建、编译器和头文件记录；dependencies/ 保存实际解析依赖的路径、SHA、导出符号、ELF 检查和无设备容器证明。源码声明是 ABI 依据，无设备检查只验证装载和符号解析，没有调用注入、恢复或 ACL 初始化。

先用随包 SHA256SUMS 核对 ZIP，再解压到新的工作目录。在解压目录运行 `python tools/native_environment_bundle.py <原ZIP绝对路径>` 校验全部包内文件。可在同一环境重新运行依赖检查；将 dependencies/plan.json 复制到 native/plan.json，然后执行 `python tools/native_dependency_check.py native`。该检查会写入 native/dependencies.json，应在工作副本执行，保留原包。重编时将 src/ 放在 /work/src，运行 tools/native030_build.py；工具仅接受无设备容器，并创建新的 /work/build，不覆盖旧构建。

不要将本包直接替换进 rc1。它尚未在黄区自定义镜像上验证；镜像或依赖不同须重做解析核对及四项现场消费、恢复、双 rank 审计。postwrite 字节与旧库相同也不迁移环境资格。HCCL 库仅在专用开发实例的 LD_PRELOAD 中使用，路径和 SHA 应与同包 environment.json 一致。源码、wheel、命名、参数和已发布标签均未修改。
''').encode('utf8')
    files['SHA256SUMS.json']=(json.dumps({n:sha(raw) for n,raw in sorted(files.items())},indent=2)+'\n').encode()
    output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(output,'x',compression=zipfile.ZIP_DEFLATED) as archive:
        for name,raw in sorted(files.items()):archive.writestr(name,raw)
    return verify(output)

if __name__=='__main__':
    import sys
    print(json.dumps(verify(sys.argv[1]),indent=2))
