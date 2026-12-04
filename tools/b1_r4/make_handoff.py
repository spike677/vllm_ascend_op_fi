"""Create an r4 handoff without changing Yellow's current r2 LATEST."""
import argparse,datetime,hashlib,json,shutil,subprocess,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def store(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf8',newline='\n')
def create(release,release_commit,validation):
    release=Path(release).resolve();archive=release.with_suffix('.zip')
    m=json.loads((release/'manifest.json').read_bytes());v=json.loads(Path(validation).read_bytes())
    assert m['status']=='P5_B1_R4_VERIFIED' and v['status']=='PASSED' and v['exit_code']==0 and v['zip_sha256']==sha(archive)
    commit=subprocess.check_output(['git','rev-parse',release_commit],cwd=ROOT).decode().strip()
    assert hashlib.sha256(subprocess.check_output(['git','show',commit+':'+archive.relative_to(ROOT).as_posix()],cwd=ROOT)).hexdigest()==sha(archive)
    latest=ROOT/'releases/yellow-handoff/LATEST.json';before=sha(latest)
    out=ROOT/'releases/yellow-handoff/p5-b1-r4';out.mkdir(exist_ok=False)
    kit=out/'yellow-kit';kit.mkdir()
    for name in ('tools','yellow-compat'):
        shutil.copytree(release/name,kit/name)
    shutil.copytree(release/'docs/manual',kit/'manual')
    for name in ('startup-and-operation.md','stop-after-clean.sh','r2-use-constraints.md','report-2.2.md'):
        shutil.copyfile(release/'docs'/name,kit/name)
    readme='''# r4 交接：黄区当前 r2 测试继续

固定 LATEST 保留 r2，本目录用于蓝区r4冻结和截图准备，黄区继续当前r2任务，后续等待负责人确认B.2交付。今晚不启动截图服务。若负责人另行指定使用r4，应从独立目录运行host_setup.sh，不覆盖仍在运行的r2。保留黄区ELF和已修正的现场启动配置，不恢复旧r1启动器。

命令格式不变。默认 stdout 是简要文字，最后一行为 JSON_FILE=/绝对路径。T1–T7 从该原件读取结果，不再对屏幕文字 json.loads；同次操作的 JSON 无需重发 RPC。yellow-compat/read_operation.py 可直接读取保存的 stdout 并核对退出码，kit_tests.py 是原 T 表的读取迁移参考。ELF 语法错误未进入 registry 时仍按原返回码判断。

先校验主包 ZIP、manifest、套件 SHA。重点检查 T1/T2 的旧重复 CFE、按名调用、实际 profile；随后按原现场标准检查效果、clean 和负例。A2 验证不构成新的 A3 资格。当前仅 7/14/30/40 在最终 r4 显示路径复测；其余截图由负责人按 profile 手动执行，不自动填写通过。

截图用标准 JSON curl，不附 logprobs；clean 的恢复摘要代替审计截图，完整审计保存在 JSON_FILE 中所指的 audit.original。报告 2.2 说明等待时长和 resource_tracker 退出提示。机制、Worker、Native 与 r3 字节一致。
'''
    (kit/'README.md').write_text(readme,encoding='utf8',newline='\n')
    (kit/'report-template.md').write_text('# r4 现场记录\n\n- ELF、CFE 前后 SHA：\n- 实际 profile 和部署身份：\n- 每条 dcat 命令退出码、stdout 和 JSON_FILE 原件 SHA：\n- T1/T2 列出与按名调用：\n- 效果、clean、两 rank 审计和负例：\n- 合入提交及剩余事项：\n',encoding='utf8')
    files=[dict(path=p.relative_to(kit).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(kit.rglob('*')) if p.is_file()]
    store(kit/'kit-manifest.json',dict(release_tag=m['tag'],release_commit=commit,files=files))
    kz=out/'yellow-kit.zip'
    with zipfile.ZipFile(kz,'x',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(kit.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(kit).as_posix())
    shutil.copytree(release/'demo',out/'demo')
    for p in (release/'host-entry').iterdir():shutil.copyfile(p,out/'demo'/p.name)
    frozen=[dict(path=p.relative_to(out).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for directory in (out/'demo',kit) for p in sorted(directory.rglob('*')) if p.is_file()]
    freeze=out/'demo-freeze-20261204-r4.json'
    store(freeze,dict(schema='dcat.demo.freeze.v1',release_tag=m['tag'],release_commit=commit,product_source_commit=m['source_commit'],release_zip_sha256=sha(archive),
         screenshot_service_started=False,entry_path='/opt/tool_0113_r4/dcat/dcat',cfe_path='/opt/tool_0113_r4/dcat/cfe.cnf',files=frozen,
         notes=['Old r1/r2 freezes unchanged.','Manual screenshot execution has not been claimed as complete.']))
    shutil.copyfile(validation,out/'release-install-check.json')
    index=dict(status='READY_NOT_CURRENT_YELLOW',version='P5-B.1-r4',tag=m['tag'],commit=commit,source_commit=m['source_commit'],zip_path=archive.relative_to(ROOT).as_posix(),
       zip_sha256=sha(archive),manifest_sha256=sha(release/'manifest.json'),kit_path=kz.relative_to(ROOT).as_posix(),kit_sha256=sha(kz),demo_freeze_sha256=sha(freeze),
       release_validation_sha256=sha(out/'release-install-check.json'),updated_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
       notes=['黄区本轮继续 r2；固定 LATEST 未切换。','后续B.2交付时同步 T1–T7 的 JSON_FILE 读取；dcat 命令不变。','今晚不启动截图；由负责人决定使用r4或B.2。'])
    store(out/'HANDOFF-INDEX.json',index)
    (out/'HANDOFF.md').write_text(readme+'\n标签：`'+m['tag']+'`\n\n发行提交：`'+commit+'`\n\nZIP SHA256：`'+sha(archive)+'`\n\nmanifest SHA256：`'+index['manifest_sha256']+'`\n\n套件 SHA256：`'+sha(kz)+'`\n',encoding='utf8',newline='\n')
    assert sha(latest)==before,'FIXED_LATEST_CHANGED'
    result=dict(tag=m['tag'],release_commit=commit,index_sha256=sha(out/'HANDOFF-INDEX.json'),zip_sha256=sha(archive),kit_sha256=sha(kz),frozen_files=len(frozen),fixed_latest_unchanged=True)
    print(json.dumps(result));return result
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('release','release-commit','validation'):p.add_argument('--'+n,required=True)
    create(**vars(p.parse_args()))
