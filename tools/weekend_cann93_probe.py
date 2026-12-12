"""CANN 9.3 or 9.2.1 S2 build only: no devices, models, ACL calls or qualification."""
import ctypes,hashlib,json,os,pathlib,subprocess,sys,time,traceback
ROOT=pathlib.Path('/work');OUT=pathlib.Path('/output/build');OUT.mkdir(exist_ok=False)
started=time.monotonic();commands=[]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(args,*,required=True):
 r=subprocess.run(args,capture_output=True,text=True,timeout=600)
 commands.append(dict(args=args,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr))
 if required and r.returncode:raise RuntimeError('COMMAND_FAILED:'+repr(args))
 return r
report=dict(schema='dcat.native-build-readonly.v1',npu_verified=False,qualification_granted=False,model_loaded=False,commands=commands)
try:
 assert not list(pathlib.Path('/dev').glob('davinci*')) and not pathlib.Path('/dev/devmm_svm').exists()
 toolkit=pathlib.Path(os.environ.get('ASCEND_TOOLKIT_HOME','/usr/local/Ascend/ascend-toolkit/latest')).resolve()
 report['toolkit']=str(toolkit);report['architecture']=run(['uname','-m']).stdout.strip()
 assert report['architecture']=='aarch64'
 report['gcc']=run(['g++','--version']).stdout
 report['bisheng']=run(['bash','-lc','command -v bisheng && bisheng --version'],required=False).stdout
 report['ccec']=run(['bash','-lc','command -v ccec && ccec --version'],required=False).stdout
 versions=list(toolkit.glob('**/version/hccl_version.h'))
 assert versions,'HCCL_VERSION_HEADER_MISSING'
 report['hccl_version_headers']=[dict(path=str(p),sha256=sha(p),text=p.read_text()) for p in versions]
 # CANN and HCCL have separate version schemes. Verify the SDK's own
 # installation record; preserve HCCL headers as ABI evidence separately.
 records=list(toolkit.glob('**/ascend_toolkit_install.info'))
 report['toolkit_install_records']=[dict(path=str(p),sha256=sha(p),text=p.read_text()) for p in records]
 target=sys.argv[1] if len(sys.argv)>1 else '93'
 assert target in ('93','921')
 def sdk(p):
  fields=dict(line.split('=',1) for line in p.read_text().splitlines() if '=' in line)
  return fields.get('package_name')=='Ascend-cann-toolkit' and (fields.get('version','').startswith('9.3.') if target=='93' else fields.get('version')=='9.2.1') and pathlib.Path(fields.get('path','')).resolve()==toolkit
 if not any(sdk(p) for p in records):raise RuntimeError('CANN_'+target+'_INSTALL_RECORD_UNPROVEN')
 report['source_files']={str(p.relative_to(ROOT/'src')):sha(p) for p in (ROOT/'src').rglob('*') if p.is_file()}
 common=['g++','-std=c++17','-O2','-Wall','-Wextra','-pthread','-I'+str(toolkit/'include')]
 native=ROOT/'src/postwrite';lib=toolkit/'lib64'
 for test in ('test_bound_addresses','test_original_snapshot','test_stream_regions'):
  run(common+[str(native/(test+'.cpp')),'-o',str(OUT/test)]);run([str(OUT/test)])
 run(common+['-fPIC','-shared',str(native/'postwrite.cpp'),'-L'+str(lib),'-lascendcl','-Wl,-soname,libdcat_postwrite.so','-o',str(OUT/'libdcat_postwrite.so')])
 run(common+['-fPIC','-shared',str(ROOT/'src/hccl_quant.cpp'),'-L'+str(lib),'-lascendcl','-ldl','-o',str(OUT/'libb3_hccl_quant.so')])
 symbols={'libdcat_postwrite.so':['dcat_pw_abi','dcat_pw_open','dcat_pw_apply','dcat_pw_restore','dcat_pw_release','dcat_pw_live','dcat_pw_open_stream_v2','dcat_pw_copy_region_v2'],
          'libb3_hccl_quant.so':['b3_hccl_arm','b3_hccl_state','b3_hccl_buffer_bytes','b3_hccl_copy_quantized','b3_hccl_error','b3_hccl_changed','b3_hccl_scale','b3_hccl_disarm']}
 for name,expected in symbols.items():
  path=OUT/name;table=run(['nm','-D','--defined-only',str(path)]).stdout
  (OUT/(name+'.symbols.txt')).write_text(table);assert all(s in {l.split()[-1] for l in table.splitlines()} for s in expected)
  run(['readelf','-h',str(path)])
  # Resolve only; do not call ABI, initialize ACL, arm, inject, or clean.
  code="import ctypes,json,sys; l=ctypes.CDLL(sys.argv[1]); print(json.dumps({'symbols':[s for s in sys.argv[2:] if hasattr(l,s)],'functions_called':False}))"
  run([sys.executable,'-I','-c',code,str(path),*expected])
 report['artifacts']={p.name:sha(p) for p in OUT.glob('*.so')};report['status']='COMPILE_AND_NO_DEVICE_CHECK_PASSED'
except BaseException:
 report['status']='FAILED';report['error']=traceback.format_exc()
finally:
 report['seconds']=time.monotonic()-started;(OUT/'build.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps({k:v for k,v in report.items() if k not in ('commands','hccl_version_headers','source_files')}))
raise SystemExit(report['status']=='FAILED')
