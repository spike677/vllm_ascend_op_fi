"""Execute the named Blue shell entry on Linux, without a session or NPU."""
import argparse,copy,json,os,shutil,subprocess,sys,tempfile
from pathlib import Path
from dcatpfi_tools.records import digest,export_cfe,load,sha_file


def run(authority,output):
    root=Path(__file__).resolve().parents[1]
    records=[copy.deepcopy(r['l3']) for r in load(authority)['records']]
    if len(records)!=49:raise ValueError('EXACT_49_REQUIRED')
    for r in records:
        r['admission_record_sha256']=digest(dict(cpu_fixture=r['mechanism']))
        r.pop('registration_sha256',None);r['registration_sha256']=digest(r)
    cfe,names=export_cfe(load(root/'dcatpfi_tools/metadata.json')['mechanisms'],records,'PRODUCT_REGISTERED')
    results=[]
    with tempfile.TemporaryDirectory() as temporary:
        tmp=Path(temporary);entry=tmp/'entry';entry.mkdir();venv=tmp/'venv';(venv/'bin').mkdir(parents=True)
        (venv/'bin/python').symlink_to(sys.executable)
        (venv/'bin/dcatpfi-registry').write_text('#!'+sys.executable+'\nfrom dcatpfi_tools.registry import main\nraise SystemExit(main())\n')
        (venv/'bin/dcatpfi-registry').chmod(0o755)
        for name in ('dcat','dcatpfi-registry'):
            shutil.copyfile(root/'tools/legacy-cfe-bin'/name,entry/name);(entry/name).chmod(0o755)
        config=entry/'cfe.cnf';config.write_text(cfe)
        l3=tmp/'l3.json';l3.write_text(json.dumps(dict(records=records)))
        env=dict(os.environ,DCATPFI_VENV=str(venv),DCAT_L3=str(l3),DEMONCAT_RUNTIME_DIR=str(tmp/'empty-runtime'),
                 PYTHONPATH=str(root)+os.pathsep+str(root/'src'),PYTHONUTF8='1',PATH=str(entry)+os.pathsep+os.environ['PATH'])
        for key in ('DCAT_SOCKET','DCAT_SESSION'):env.pop(key,None)
        def case(command,expected):
            proc=subprocess.run(['dcat',command],cwd=tmp,env=env,capture_output=True,text=True,timeout=30)
            results.append(dict(command=command,expected_exit=expected,actual_exit=proc.returncode,
                stdout=proc.stdout,stderr=proc.stderr,passed=proc.returncode==expected))
        for name in names:
            for verb in ('show','inject','query','clean'):case(verb+' '+name,0 if verb=='show' else 5)
        for command,code in [('list fault',0),('list fault (all) values (true)',0),
                ('list fault (class) values (A.precision)',0),('query fault',5),
                ('inject 99.unknown',4),('inject 18.api_half 1',2),('show 18.api_half 1',2)]:case(command,code)
        config.write_text(cfe.replace('enable $mechanism$','enable $missing_value$'));case('inject 18.api_half',2)
        config.write_text(cfe.replace('enable $mechanism$','enable $mechanism$ #absent#'));case('inject 18.api_half',5)
        config.write_text(cfe.replace('+ = dcatpfi-registry ','+ = untrusted-executable '));case('inject 18.api_half',5)
        config.unlink();case('list fault',5)
        # Reproduce Yellow's exact P5-A conditions with the P5-A registry,
        # not a newer registry with additional qualification warnings.
        yellow=load(root/'yellow-six.json')
        config.write_bytes((root/'legacy/registration/acceptance.cfe').read_bytes())
        env['DCAT_L3']=str(root/'legacy/registration/acceptance-l3.json')
        (venv/'bin/dcatpfi-registry').write_text('#!'+sys.executable+'\nimport sys\nsys.path.insert(0,'+repr(str(root/'legacy/reviewer'))+')\nfrom dcatpfi_tools.registry import main\nraise SystemExit(main())\n')
        for expected in yellow['rows']:
            proc=subprocess.run(['dcat',expected['command']],cwd=tmp,env=env,capture_output=True,text=True,timeout=30)
            exact=proc.returncode==expected['exit_code'] and proc.stdout==expected['stdout'] and proc.stderr==expected['stderr']
            results.append(dict(command=expected['command'],expected_exit=expected['exit_code'],actual_exit=proc.returncode,
                stdout=proc.stdout,stderr=proc.stderr,passed=exact,check='EXACT_YELLOW_P5_A_STDOUT_STDERR_EXIT',expected=expected))
    report=dict(status='PASSED' if all(r['passed'] for r in results) else 'FAILED',
        evidence_kind='ACTUAL_BLUE_NAMED_SHELL_ENTRY_AND_REGISTRY_NO_SESSION',yellow_elf_executed=False,
        source_sha256={n:sha_file(root/n) for n in ['tools/legacy-cfe-bin/dcat','tools/legacy-cfe-bin/dcatpfi-registry','dcatpfi_tools/dcat_compat.py','dcatpfi_tools/legacy_entry.py','dcatpfi_tools/registry.py']},
        cases=len(results),passed=sum(r['passed'] for r in results),rows=results)
    Path(output).write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='rows'}))
    return 0 if report['status']=='PASSED' else 1

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--authority',required=True);parser.add_argument('--output',required=True)
    raise SystemExit(run(**vars(parser.parse_args())))
