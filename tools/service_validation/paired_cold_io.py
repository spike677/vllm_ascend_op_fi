"""Single private traffic sample on an already started, read-only Q4 replacement.

No launcher or write command. Use the installed Unix socket for idle checks
and the registered loopback API for metrics and the seven fixed test requests.
Never refresh admission, clear an isolation marker, or retry a submission.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import os
import secrets
import time

from dcatpfi_tools import service_dedicated_worker as worker, service_socket
from dcatpfi_tools.service_dedicated_gate import check_registrations, lease, read_record, save
from dcatpfi_tools.service_install import installed_files
from dcatpfi_tools.service_resident_recheck import declared
from fault_injection.b3.environment import fingerprint
from . import paired_recovery as checks, paired_routes, visual_cases
from .dedicated_review import require


def _request(port,body=None):
    """No proxy, redirects, arbitrary URL, retries, or request headers in evidence."""
    require(type(port) is int and 0<port<65536 and port not in (8181,8182),'COLD_PRIVATE_PORT')
    conn=http.client.HTTPConnection('127.0.0.1',port,timeout=10 if body is None else 300)
    try:
        if body is None:
            conn.request('GET','/metrics')
        else:
            conn.request('POST',visual_cases.ENDPOINT,body,headers={
                'Content-Type':'application/json','X-Dcat-Test':os.environ['DCAT_TESTER_KEY']})
        response=conn.getresponse()
        require(response.status==200,'COLD_HTTP_'+str(response.status))
        limit=(4 if body is None else 1)<<20
        payload=response.read(limit+1)
        require(0<len(payload)<=limit,'COLD_RESPONSE_SIZE')
        return payload
    finally:
        conn.close()


def _ack(view,marker,ack,count):
    require(ack['query']==marker and ack['run']==view['frontend']['run']==marker['run']
            and ack['boot']==view['api_boot'] and ack['pid']==view['api_pid']
            and ack['failed'] is False and all(type(ack[k]) is int and ack[k]==v for k,v in
                [('api',0),('accepted',count),('complete',count),('inflight',0),('unfinished',0)]),
            'COLD_GATE_COUNTERS')


class _Local:
    def __init__(self,variant,images):
        require(worker.ep_resident() and worker.paired_layout()==('q4',2)
                and worker.scope()==(variant,) and declared() is not None,'COLD_PROFILE')
        self.directory=worker.environment()
        self.output=self.directory/'replacement-checks'
        self.variant=variant
        self.view=read_record(self.directory/'start-0')
        self.read=read_record(self.directory/'resident-read.json')
        self.run=self.view['frontend']['run']
        self.port=self.view['frontend']['port']
        self.images=images
        self.claimed=False
        self._check()

    def _check(self):
        folder=self.directory
        check_registrations(folder,[0])
        require(worker.environment()==folder and folder.name==self.run
                and worker.scope()==(self.variant,) and declared()==self.read['summary']['reference']
                and fingerprint(read_record(folder/'resident-origin.json'))==declared()
                and read_record(folder/'open')==dict(run=self.run,generation=0)
                and not any((folder/k).exists() for k in ('permit.json','isolated','hold'))
                and read_record(folder/'start-0')==self.view
                and read_record(folder/'resident-read.json')==self.read,'COLD_GATE_DRIFT')
        require(type(self.port) is int and 0<self.port<65536 and self.port not in (8181,8182),
                'COLD_PRIVATE_PORT')

    def started(self,name):
        require(name=='replacement','COLD_LABEL')
        return self.output.exists()

    def doc(self,name):
        if not self.claimed:
            return {'startup':[self.view],'resident-read':self.read,'route-images':self.images}[name]
        return read_record(self.output/(name+'.json'))

    def _save(self,name,value):
        with (self.output/(name+'.json')).open('x',encoding='utf-8') as out:
            json.dump(value,out,sort_keys=True,allow_nan=False)

    def _confirm(self,tag,count):
        # PairGate.respond supplies frontend completion and engine unfinished counts.
        # Serialize the read barrier with admission. No pause or resume here.
        root=self.directory
        with lease(root,True) as acquired:
            require(acquired,'COLD_GATE_BUSY')
            self._check()
            if not self.claimed:
                require(tag=='replacement-before-idle','COLD_ORDER')
                self.output.mkdir(mode=0o700)
                self.claimed=True
                self._save('startup',[self.view])
                self._save('resident-read',self.read)
                self._save('route-images',self.images)
            marker=dict(run=self.run,operation=secrets.token_hex(16),nonce=secrets.token_hex(16))
            save(root/'review',marker)
            end=time.monotonic()+10
            while True:
                require(time.monotonic()<end and read_record(root/'review')==marker,'COLD_GATE_TIMEOUT')
                ack=read_record(root/'ack-0')
                if ack['query']==marker:
                    break
                time.sleep(.04)
            self._save(tag+'-ack',ack)
            _ack(self.view,marker,ack,count)
            self._check()

    def idle(self,tag):
        count={'replacement-before-idle':0,'replacement-after-idle':len(self.images)}[tag]
        self._confirm(tag,count)
        self._save(tag,service_socket.call('status',{}))
        self._check()

    def metrics(self,tag,reference):
        self._check()
        require(reference==fingerprint(self.read),'COLD_REFERENCE')
        text=_request(self.port).decode('utf-8')
        lines=[s for s in text.splitlines() if s.startswith('vllm:request_success_total{')]
        self._save(tag,dict(api_boot=self.view['api_boot'],run=self.run,port=self.port,
                            path='/metrics',http=200,reference=reference,lines=lines))
        self._check()

    def infer(self,tag,path,requests):
        self._check()
        require(self.claimed and tag=='replacement-new' and path==visual_cases.ENDPOINT
                and requests==tuple(enumerate(paired_routes.request_bytes(self.images))),'COLD_INPUTS')
        self._save('submission',dict(run=self.run,requests=[hashlib.sha256(b).hexdigest() for _,b in requests]))

        def submit(pair):
            i,body=pair
            raw=_request(self.port,body)
            with (self.output/f'choice-{i}.raw').open('xb') as f:
                f.write(raw)
            answer=json.loads(raw)
            ids,text,reason=visual_cases.choice(answer,4)
            return dict(index=i,input_sha256=hashlib.sha256(body).hexdigest(),
                        tokens=ids,text=text,reasoning=reason,response=answer)

        with ThreadPoolExecutor(max_workers=len(requests)) as executor:
            self._save(tag,list(executor.map(submit,requests)))
        self._check()

    def isolate(self):
        if self.claimed:
            # Never overwrite an existing reason or mark a replacement owned by another run.
            require(read_record(self.directory/'start-0')==self.view,'COLD_ISOLATION_OWNER')
            try:
                with (self.directory/'isolated').open('x',encoding='utf-8') as f:
                    json.dump(dict(reason='COLD_PRIVATE_CHECK_FAILED',api=0,run=self.run),f)
            except FileExistsError:
                pass


def replay(directory,cycle,*,variant):
    """Reconcile the raw responses and both independent API barriers as well as Worker status."""
    def doc(tag):
        return read_record(directory/(tag+'.json'))
    result=checks.replay(doc,cycle,variant=variant)
    view,=doc('startup')
    proof=result['private_inference']
    require(doc('submission')==dict(run=result['service'],requests=proof['requests_sha256']),'COLD_SUBMISSION')
    before,after=[doc('replacement-'+phase+'-idle-ack') for phase in ('before','after')]
    for ack,count in ((before,0),(after,proof['requests'])):
        _ack(view,ack['query'],ack,count)
    initial=doc('resident-read')['hold']['operation']
    require(len({initial,before['query']['operation'],after['query']['operation']})==3
            and before['query']['nonce']!=after['query']['nonce'],'COLD_ACK_REUSED')
    for row in doc('replacement-new'):
        raw=(directory/f"choice-{row['index']}.raw").read_bytes()
        require(fingerprint(json.loads(raw))==fingerprint(row['response']),'COLD_RAW_MISMATCH')
    return dict(result,api_barriers=fingerprint([before,after]))


def run(cycle,*,variant,images):
    """Caller owns the dedicated instance. This never launches or releases it."""
    require(installed_files()['sha256']==cycle['installed'],'COLD_INSTALL')
    local=_Local(variant,images)
    verified=checks.execute(local,cycle,variant=variant)
    try:
        report=replay(local.output,cycle,variant=variant)
        require(report==dict(verified,api_barriers=report['api_barriers']),'COLD_RECORD_DRIFT')
        local._check()
        local._save('report',report)
        return report
    except BaseException as first:
        try:
            local.isolate()
        except BaseException as exc:
            raise first from exc
        raise
