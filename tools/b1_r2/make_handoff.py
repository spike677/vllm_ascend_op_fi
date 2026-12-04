"""Create a fresh r2 handoff only from a committed, validated release archive."""
import argparse,datetime,hashlib,json,shutil,subprocess,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def store(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf8',newline='\n')
def create(release,release_commit,validation):
    release=Path(release).resolve();assert release.is_relative_to(ROOT/'releases')
    archive=release.with_suffix('.zip');manifest=json.loads((release/'manifest.json').read_bytes());checked=json.loads(Path(validation).read_bytes())
    assert checked['status']=='PASSED' and checked['exit_code']==0 and checked['zip_sha256']==sha(archive)
    commit=subprocess.check_output(['git','rev-parse',release_commit],cwd=ROOT).decode().strip();assert len(commit)==40
    committed=subprocess.check_output(['git','show',commit+':'+archive.relative_to(ROOT).as_posix()],cwd=ROOT)
    assert hashlib.sha256(committed).hexdigest()==sha(archive),'RELEASE_NOT_COMMITTED_BYTE_IDENTICALLY'
    out=ROOT/'releases/yellow-handoff/p5-b1-r2';out.mkdir(exist_ok=False)
    kit=out/'yellow-kit';kit.mkdir();shutil.copytree(release/'tools',kit/'tools');shutil.copytree(release/'docs/manual',kit/'manual')
    for name in ('startup-and-operation.md','yellow-r2-migration.md','demo-host-preparation.md'):
        shutil.copyfile(release/'docs'/name,kit/name)
    readme='# B.1-r2 接入材料\n\n先校验主包 ZIP 与 manifest，再解压本材料。使用 tools/host_setup.sh 重新开始，完整启动命令见 startup-and-operation.md 和 manual/；不再使用 r1 的 kit_extension.py 或旧 start_service.sh。重点核对现场 ELF 的 T1/T2：旧重复 CFE 能否列出和按名调用。工具只提供配置、安装与回滚，不自动启动截图服务。测试验收环境的证据不能冒充现场 ELF 或 A3 资格。\n\n本材料是 r2 的显式接入步骤，未把旧版 T0–T10 自动脚本复制为新版本。各步骤对应关系见 yellow-r2-migration.md。主包包含逐行 demo.sh、图片、请求样例、报告和原件索引。\n'
    (kit/'README.md').write_text(readme,encoding='utf8',newline='\n')
    (kit/'report-template.md').write_text('# 现场合入回报\n\n- 实际镜像、软件栈、硬件、模型制品 SHA：\n- 安装前/后的 CFE SHA 与重复项警告：\n- 实际 dcat ELF SHA：\n- T1：无逐行环境文件的 show、未知名字、额外参数及退出码：\n- T2：list/按名字调用及当前 profile 适用性：\n- 实际执行项、效果、clean、两 rank 审计：\n- 原件目录与 SHA：\n- master 合入提交、剩余事项：\n',encoding='utf8',newline='\n')
    files=[dict(path=p.relative_to(kit).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(kit.rglob('*')) if p.is_file()]
    store(kit/'kit-manifest.json',dict(release_tag=manifest['tag'],release_commit=commit,files=files,scope='Explicit r2 installation and manual vLLM startup; no legacy experiment extension'))
    kit_zip=out/'yellow-kit.zip'
    with zipfile.ZipFile(kit_zip,'x',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(kit.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(kit).as_posix())
    shutil.copytree(release/'demo',out/'demo')
    for p in (release/'host-entry').iterdir():shutil.copyfile(p,out/'demo'/p.name)
    frozen=[]
    for directory in (out/'demo',kit/'manual'):
        for p in sorted(directory.rglob('*')):
            if p.is_file():frozen.append(dict(path=p.relative_to(out).as_posix(),bytes=p.stat().st_size,sha256=sha(p)))
    freeze=dict(schema='dcat.demo.freeze.v1',frozen_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),release_tag=manifest['tag'],release_commit=commit,release_zip_sha256=sha(archive),product_source_commit=manifest['source_commit'],optional_source_commit=manifest['optional_source_commit'],screenshot_service_started=False,owner_confirmation_required=True,entry_path='/opt/tool_0113_r2/dcat/dcat',cfe_path='/opt/tool_0113_r2/dcat/cfe.cnf',files=frozen,notes=['r1 frozen files remain unchanged.','Use explicit per-profile vLLM commands after owner confirmation.'])
    freeze_path=out/'demo-freeze-20261204-r2.json';store(freeze_path,freeze)
    shutil.copyfile(validation,out/'release-install-check.json')
    plan=readme+'\n发行标签：`'+manifest['tag']+'`。发行提交：`'+commit+'`。\n\n主包 SHA256：`'+sha(archive)+'`。manifest SHA256：`'+sha(release/'manifest.json')+'`。\n\n升级后 B.2/v1.1 不包含在本次包内，TP4 不新增资格，msprobe 共存未验证。截图在测试验收环境完成，现场仅按自己的合入和验收流程处理。\n'
    (out/'yellow-plan.md').write_text(plan,encoding='utf8',newline='\n')
    latest=dict(status='READY',version='P5-B.1-r2',tag=manifest['tag'],commit=commit,zip_path=archive.relative_to(ROOT).as_posix(),zip_sha256=sha(archive),kit_path=kit_zip.relative_to(ROOT).as_posix(),kit_sha256=sha(kit_zip),plan_path=(out/'yellow-plan.md').relative_to(ROOT).as_posix(),updated_at=freeze['frozen_at'],notes=['黄区从本版 tools/host_setup.sh 重新开始；重点检查 T1、T2 在旧重复 CFE 下的现场 ELF list/按名调用。','使用安装包中的固定 DemonCATWorkerExtension 和显式 vLLM 命令；不要复用 r1 的实验扩展启动脚本。','7/14/18 与 r1 精确一致、视觉九项和第40行通过；B8 两处接线已修复并经正式 dcat 入口通过，8K/通信含独立窗口原件，逐项结果见报告。其余文本项待负责人手动实跑，不宣称31行全部通过；A2证据不等同A3资格。','截图版本已冻结但尚未启动，等待负责人确认；机制和Native字节不变。'])
    store(out/'HANDOFF-INDEX.json',dict(latest,manifest_sha256=sha(release/'manifest.json'),demo_freeze_sha256=sha(freeze_path),release_validation_sha256=sha(out/'release-install-check.json')))
    store(out.parent/'LATEST.json',latest)
    (out.parent/'LATEST.md').write_text('# 最新黄区交付：P5-B.1-r2\n\n状态：READY。\n\n'+plan+'\n套件 SHA256：`'+sha(kit_zip)+'`。\n\n详细索引：[HANDOFF-INDEX.json](p5-b1-r2/HANDOFF-INDEX.json)。截图启动仍需负责人确认。\n',encoding='utf8',newline='\n')
    result=dict(tag=manifest['tag'],release_commit=commit,zip_sha256=sha(archive),index_sha256=sha(out/'HANDOFF-INDEX.json'),kit_sha256=sha(kit_zip),frozen_files=len(frozen));print(json.dumps(result))
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('release','release-commit','validation'):p.add_argument('--'+k,required=True)
    create(**vars(p.parse_args()))
