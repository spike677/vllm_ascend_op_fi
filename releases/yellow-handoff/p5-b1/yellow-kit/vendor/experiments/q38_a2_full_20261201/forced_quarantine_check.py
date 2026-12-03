"""Final test-only C probe inside an already completed repair window.

The real canary runs, then this test withholds its proof. No tensor, count or
actual result is modified. The quarantined service is subsequently shut down;
no later acceptance item may use it. Backend remains private to this ingress.
"""
import json
import threading
import urllib.error
import urllib.request
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


@contextmanager
def ingress(client, send, request_context=None):
    calls=[]
    context=request_context or (lambda:client.request({'tokens':4}))
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*unused):pass
        def reply(self,status,body):
            raw=json.dumps(body).encode()
            self.send_response(status);self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
        def do_GET(self):
            if self.path!='/ready':return self.reply(404,dict(error='UNKNOWN_PATH'))
            state=client.readiness();self.reply(state['http_status'],state)
        def do_POST(self):
            if self.path!='/infer':return self.reply(404,dict(error='UNKNOWN_PATH'))
            try:
                with context():
                    calls.append('backend_submission');result=send()
                self.reply(200,result)
            except Exception as error:
                self.reply(503,dict(error=str(error),readiness=client.readiness()))
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    def request(path,post=False):
        req=urllib.request.Request('http://127.0.0.1:'+str(server.server_port)+path,
                                   data=b'' if post else None)
        try:
            with urllib.request.urlopen(req,timeout=300) as response:
                return dict(http_status=response.status,body=json.load(response))
        except urllib.error.HTTPError as error:
            return dict(http_status=error.code,body=json.load(error))
    try:yield request,calls
    finally:server.shutdown();server.server_close();thread.join(timeout=5)


def run(*,ex,suite,boot,persistent,send,canary,http_state,source_sha,output):
    from demoncat.runtime.vllm_ascend.worker_extension.persistent_ingress import PersistentIngress
    from demoncat.runtime.vllm_ascend.worker_extension.persistent_product_host import PersistentProductClient
    from demoncat.runtime.vllm_ascend.worker_extension.external_persistent_runtime import PersistentFaultConfig
    from demoncat.runtime.vllm_ascend.worker_extension.product_errors import product_control_reply
    mechanism='external.row2_faulty_requant'
    record=dict(status='STARTED',scope='TEST_ONLY_NOT_QUALIFICATION',mechanism=mechanism,
        source_manifest_sha256=source_sha,failure='WITHHELD_CANARY_PROOF_AFTER_REAL_CANARY',
        backend_private=True,service_reuse_forbidden=True)
    def save():output.write_text(json.dumps(record,indent=2)+'\n')
    save()
    record['selection']=suite('select',mechanism=mechanism)
    record['permit']=boot('permit',mechanisms=[mechanism],attempt='forced-quarantine',source_manifest_sha256=source_sha)
    gate=PersistentIngress(validate_request=lambda r:None if r=={'tokens':4} else 'TEST_RANGE',
        drain_backend=lambda **unused:dict(inflight=http_state['pending']+http_state['uncertain'],
            pending_submissions=http_state['pending'],aborts_completed=http_state['uncertain']==0))
    withholding=False
    def probe():
        persistent('canary_start');send(canary);result=persistent('canary_end')
        if withholding:
            record['actual_recovery_canary']=result;save()
            raise RuntimeError('FORCED_CANARY_PROOF_UNAVAILABLE_TEST_ONLY')
        return result
    client=PersistentProductClient(ex,PersistentFaultConfig('external','row2_faulty_requant'),
        operator='v2-example',ingress=gate,run_canary=probe,canary_request={'tokens':4},
        control_boundary=lambda owner,snapshot:persistent('boundary',dict(owner=owner,snapshot=snapshot)),timeout=120)
    force=lambda action,options:ex.collective_rpc('forced_model_failure',args=(action,options))
    try:
        record['attachment']=client.attach();record['workers']=client.members
        record['enabled']=client.enable();save()
        record['armed']=force('arm',dict(mechanism=mechanism,ranks=[1]))
        if len(record['armed'])!=2 or any(r.get('status')!='ARMED' for r in record['armed']):
            raise ValueError('FORCED_QUARANTINE_ALL_RANK_ARM_REQUIRED')
        withholding=True
        with ingress(client,lambda:send(canary)) as (request,calls):
            record['fault_request']=request('/infer',True)
            record['settled']=client.status();save()
            rows=(record['settled'].get('model_failure') or {}).get('ranks',[])
            if len(rows)!=2 or any(r.get('classification')!='C' for r in rows):
                raise ValueError('FORCED_QUARANTINE_ALL_RANK_C_REQUIRED')
            if record['fault_request']['http_status']!=200 or not record.get('actual_recovery_canary'):
                raise ValueError('FORCED_QUARANTINE_REAL_FORWARD_AND_CANARY_REQUIRED')
            record['readiness']=request('/ready')
            record['ordinary_request']=request('/infer',True)
            record['new_enable']=product_control_reply(client.enable)
            record['backend_submission_count']=len(calls)
            if (record['readiness']['http_status']!=503 or record['ordinary_request']['http_status']!=503
                    or record['new_enable']['exit_code']!=4 or len(calls)!=1):
                raise ValueError('FORCED_QUARANTINE_INGRESS_NOT_CLOSED')
        record['after_request']=force('query',{})
        if [r.get('fired') for r in sorted(record['after_request'],key=lambda r:r['rank'])]!=[False,True]:
            raise ValueError('FORCED_QUARANTINE_SINGLE_RANK_REQUIRED')
        record['removed']=force('remove',{})
        if any(r.get('status')!='REMOVED' for r in record['removed']):
            raise ValueError('FORCED_QUARANTINE_TEST_WRAPPER_NOT_REMOVED')
        record['permit_removed']=boot('remove_permit')
        record['audit']=dict(recovery_required=True,workers=suite('audit'),
            readiness=client.readiness(),service_reuse_forbidden=True)
        record['status']='C_QUARANTINE_PASSED_SERVICE_MUST_END';save()
        return record
    except BaseException as error:
        record.update(status='FAILED',error=repr(error));save();raise
