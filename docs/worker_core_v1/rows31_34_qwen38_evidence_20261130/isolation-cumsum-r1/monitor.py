import subprocess,json,time,datetime,pathlib,re,os
root=pathlib.Path('/home/dcat-rows3134-qwen38-20261130/isolation-cumsum-r1');root.mkdir(parents=True,exist_ok=True)
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def log(d):
 with (root/'events.jsonl').open('a') as f:f.write(json.dumps(dict(utc=utc(),**d))+'\n')
(root/'pid').write_text(str(os.getpid()));log(dict(event='START',method='bounded docker-stop filter',batch='atk_q_cumsum-45f6e0ddda514c4b',cards=[2,5],max_seconds=3600))
end=time.monotonic()+3600
try:
 while time.monotonic()<end and not (root/'STOP').exists():
  ids=subprocess.check_output(['docker','ps','--filter','name=atk_q_cumsum-45f6e0ddda514c4b','-q'],text=True).split()
  for cid in ids:
   info=json.loads(subprocess.check_output(['docker','inspect',cid],text=True))[0]
   devices={int(m.group(1)) for d in info['HostConfig'].get('Devices',[]) if (m:=re.fullmatch('/dev/davinci(\d+)',d['PathOnHost']))}
   name=info['Name'].lstrip('/')
   if name.startswith('atk_q_cumsum-45f6e0ddda514c4b') and devices and devices<={2,5} and not info['HostConfig'].get('Privileged'):
    r=subprocess.run(['docker','stop','-t','10',cid],capture_output=True,text=True,timeout=30)
    log(dict(event='STOP_CONTAINER',id=cid,name=name,image=info['Config']['Image'],devices=sorted(devices),returncode=r.returncode,stdout=r.stdout,stderr=r.stderr))
   else:log(dict(event='PRESERVED_OUTSIDE_SCOPE',id=cid,name=name,devices=sorted(devices)))
  time.sleep(5)
finally:
 log(dict(event='END',restore='Monitor exited; dispatcher never modified; no further stops',stop_file=(root/'STOP').exists()))
 (root/'ended.json').write_text(json.dumps(dict(utc=utc(),restored=True,dispatcher_modified=False)))
