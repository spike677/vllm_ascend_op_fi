"""Local dcat control transport for operator-selected, exclusive position validation."""
import json
import os
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler,HTTPServer
from .position_admin import require


class PositionControl:
    def __init__(self,call,rpc,facts,passed):
        self.call,self.rpc=call,rpc
        self.boots={(w['rank'],w['pid']) for w in facts}
        self.passed=passed
        self.active=self.selected=None
        self.isolated=False
        self.lock=threading.RLock()

    def select(self,name,site):
        with self.lock:
            require(not self.isolated and not self.active,'ACTIVE_OR_UNCERTAIN')
            require(site in self.passed.get(name,()),'ADMIN_TRIAL_REQUIRED')
            self.selected=(name,site)

    def command(self,action,payload):
        with self.lock:
            start=time.monotonic()
            if self.isolated:return dict(exit_code=5,recovery_required=True,code='RESTART_REQUIRED')
            n=payload.get('name')
            if (action not in ('enable','status','clean') or not self.selected
                    or (action=='enable' and (self.active or self.selected[0]!=n or
                         not payload.get('owner') or 'target_filter' in payload))
                    or (action!='enable' and not self.active)):
                return dict(exit_code=4,state_unchanged=True,code='POSITION_NOT_SELECTED_OR_OWNER_CONFLICT')
            n,k=self.selected
            op={'enable':'arm','status':'status','clean':'close'}[action]
            try:
                if op!='status':
                    require(not self.call('/is_paused')['is_paused'],'OTHER_CONTROLLER_PAUSED')
                    require(self.call('/pause?mode=wait&clear_cache=false',{})['status']=='paused','PAUSE_UNPROVEN')
                result=self.rpc('position14',op,n,k)
                require(len(result)==len(self.boots) and {(r['rank'],r['pid']) for r in result}==self.boots,'RANK_DRIFT')
                require(all('error' not in w and w.get('site')==k and w.get('name')==n for w in result),str(result)[:800])
                if op=='arm':self.active=payload['owner']
                if op=='close':
                    require(all(w['restored'] for w in result),'RESTORE_UNPROVEN')
                    self.active=None
                    self.selected=None
                if op!='status':require(self.call('/resume',{})['status']=='resumed','RESUME_UNPROVEN')
                ranks=[]
                for w in result:
                    target=dict(site=k,applied=w['writes'],consumed=w['reads'],failed=w['failed'])
                    value=dict(recipe=dict(name=n),owner=self.active,targets=[target],proof=w)
                    ranks.append(dict(rank=w['rank'],ok=True,value=value))
                return dict(exit_code=0,ranks=ranks,elapsed_seconds=time.monotonic()-start,
                            provider='DEDICATED_POSITION_TRIAL',qualification_granted=False)
            except Exception as ex:
                self.isolated=True
                return dict(exit_code=5,code=str(ex),recovery_required=True)


@contextmanager
def serve(controller):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path!='/b3/control':return self.send_error(404)
            size=int(self.headers.get('Content-Length',0))
            if not 0<size<=8192:return self.send_error(400)
            msg=json.loads(self.rfile.read(size))
            result=controller.command(msg['action'],msg['payload'])
            out=json.dumps(result).encode()
            self.send_response(200)
            self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(out)))
            self.end_headers()
            self.wfile.write(out)
    with HTTPServer(('127.0.0.1',0),Handler) as server:
        thread=threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        try:yield 'http://127.0.0.1:'+str(server.server_port)
        finally:
            server.shutdown()
            thread.join()
