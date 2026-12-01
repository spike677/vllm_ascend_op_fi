"""Bounded, reversible dispatch isolation authorized for physical cards 2/5."""
import datetime,json,pathlib,re,subprocess,sys,time

def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()

def monitor(root,seconds):
    root=pathlib.Path(root);root.mkdir(parents=True,exist_ok=True)
    end=time.monotonic()+seconds
    def log(**row):
        with (root/'isolation.jsonl').open('a') as f:f.write(json.dumps({'utc':utc(),**row})+'\n')
    log(event='start',cards=[2,5],seconds=seconds,method='bounded docker stop for containers exclusively mapping cards 2/5; no dispatcher configuration changes')
    try:
        while time.monotonic()<end and not (root/'release').exists():
            ids=subprocess.check_output(['docker','ps','-q'],text=True).split()
            inspected=subprocess.run(['docker','inspect',*ids],capture_output=True,text=True,timeout=20) if ids else None
            if inspected and inspected.returncode:
                log(event='inspect_race',stderr=inspected.stderr[:500])
            rows=json.loads(inspected.stdout) if inspected and inspected.stdout.strip() else []
            for c in rows:
                if c['Config'].get('Labels',{}).get('dcat.task')=='historical-three' or c['Name'].startswith('/dcat-historical-'):continue
                paths=[d['PathOnHost'] for d in c['HostConfig'].get('Devices') or []]
                cards={int(m.group(1)) for p in paths if (m:=re.fullmatch('/dev/davinci([0-9]+)',p))}
                if cards and cards<={2,5}:
                    try:r=subprocess.run(['docker','stop','--time','10',c['Id']],capture_output=True,text=True,timeout=30)
                    except subprocess.TimeoutExpired:
                        log(event='stop_timeout',container=c['Name'],id=c['Id']);continue
                    log(event='stop',container=c['Name'],id=c['Id'],image=c['Config']['Image'],cards=sorted(cards),returncode=r.returncode,stderr=r.stderr)
            time.sleep(5)
    finally:log(event='end',restoration='stop loop exited; dispatch configuration was never changed; stopped instances retained')

if __name__=='__main__':monitor(sys.argv[1],int(sys.argv[2]))
