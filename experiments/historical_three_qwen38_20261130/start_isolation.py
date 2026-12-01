import base64,pathlib,subprocess,sys
source=base64.b64encode(pathlib.Path(__file__).with_name('exclusive_window.py').read_bytes()).decode()
code="""import pathlib,subprocess,base64,json
p=pathlib.Path('/home/dcat-historical-three-20261130')/NAME
p.mkdir(exist_ok=False)
(p/'monitor.py').write_bytes(base64.b64decode(SOURCE))
x=subprocess.Popen(['/root/miniconda3/bin/python','-S',str(p/'monitor.py'),str(p),SECONDS],stdout=(p/'monitor.log').open('w'),stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps({'root':str(p),'pid':x.pid}))
""".replace('NAME',repr(sys.argv[1])).replace('SOURCE',repr(source)).replace('SECONDS',repr(sys.argv[2]))
r=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=code,text=True,capture_output=True);print(r.stdout);print(r.stderr);r.check_returncode()
