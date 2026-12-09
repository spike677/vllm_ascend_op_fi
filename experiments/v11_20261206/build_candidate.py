"""Create an unpublished v1.1 wheel and source/test archive for no-device checks."""
import base64,csv,hashlib,io,json,pathlib,subprocess,sys,tarfile,zipfile
ROOT=pathlib.Path(__file__).resolve().parents[2]


def main(output):
    output=pathlib.Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    subprocess.run([sys.executable,str(ROOT/'experiments/v11_20261206/run_cpu.py'),str(output/'cpu.json')],check=True)
    files={ROOT/'fault_injection/effect_summary.py'}
    for folder in ('fault_injection/b3','experiments/b3_full_20261205','experiments/v11_20261206'):
        files.update(p for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.cpp','.h','.txt','.sha256'))
    files.update((ROOT/'dcatpfi_tools').glob('b3_*.py'))
    # Offline assessor/export tests must run from the unpacked candidate too.
    # These support files enter the source archive, not the product wheel.
    files.add(ROOT/'tools/assess_contract_survey.py')
    files.add(ROOT/'docs/v1.1-20261206/entry-audit-20261207/kit-a6-launch-notes.md')
    ext=ROOT/'src/demoncat/runtime/vllm_ascend/worker_extension'
    files.update(ext.glob('b3_*.py'));files.add(ext/'v11_survey_extension.py');files.add(ext/'v11_contract_extension.py')
    files.add(ext/'v11_kv_release.py')
    manifest={str(p.relative_to(ROOT)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    raw=json.dumps(manifest,sort_keys=True).encode();(output/'source-manifest.json').write_bytes(raw)
    info='dcatpfi_b3_candidate-0.0.0.dev1.dist-info'
    contents={name.removeprefix('src/'):(ROOT/name).read_bytes() for name in manifest if name.startswith(('fault_injection/','dcatpfi_tools/','src/'))}
    contents[info+'/METADATA']=b'Metadata-Version: 2.1\nName: dcatpfi-b3-candidate\nVersion: 0.0.0.dev1\nRequires-Python: >=3.10\n'
    contents[info+'/WHEEL']=b'Wheel-Version: 1.0\nGenerator: v11-candidate\nRoot-Is-Purelib: true\nTag: py3-none-any\n'
    contents[info+'/entry_points.txt']=b'[console_scripts]\ndcat-b3 = dcatpfi_tools.b3_cli:main\ndcatpfi-b3-registry = dcatpfi_tools.b3_registry:main\ndcatpfi-b3-serve = dcatpfi_tools.b3_serve:main\ndcatpfi-b3-effect = dcatpfi_tools.b3_effect:main\n'
    record=io.StringIO(newline='');writer=csv.writer(record)
    for name,data in sorted(contents.items()):writer.writerow([name,'sha256='+base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode(),len(data)])
    writer.writerow([info+'/RECORD','','']);contents[info+'/RECORD']=record.getvalue().encode()
    wheel=output/'dcatpfi_b3_candidate-0.0.0.dev1-py3-none-any.whl'
    with zipfile.ZipFile(wheel,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name,data in sorted(contents.items()):z.writestr(name,data)
    with tarfile.open(output/'input.tar.gz','w:gz') as archive:
        for name in manifest:archive.add(ROOT/name,arcname='source/'+name,recursive=False)
        for p in (output/'source-manifest.json',output/'cpu.json',wheel):archive.add(p,arcname=p.name,recursive=False)
    result=dict(candidate=output.name,published=False,frozen=False,files=len(manifest),
                source_manifest_sha256=hashlib.sha256(raw).hexdigest(),
                wheel_sha256=hashlib.sha256(wheel.read_bytes()).hexdigest(),
                archive_sha256=hashlib.sha256((output/'input.tar.gz').read_bytes()).hexdigest())
    (output/'prepare.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':main(sys.argv[1])
