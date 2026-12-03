"""Dedicated Yellow kit facade; uses the frozen installed product and reference host."""
import contextlib,hashlib,json,os,socket,socketserver,struct,threading,time
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from b1_control_view import cli_view
from b1_measurement_archive import ArchivedMeasurement


def frontend_entries(document,caps,scenario):
    from copy import deepcopy
    from dcatpfi_tools.records import digest
    if scenario=='unverified':return []
    entries=[]
    for name,rows in caps.items():
        record=next(r for r in document['records'] if r['l3']['mechanism']==name)
        entry=deepcopy(record['l3']);entry.pop('registration_sha256')
        entry.update(deployment_sha256=rows[0]['registration_sha256'],deployment_id=rows[0]['registration_sha256'],
            admission_record_sha256=rows[0]['admission_record_sha256'],
            validated_range=deepcopy(record['environment']['range']),range=deepcopy(rows[0]['range']))
        entry['registration_sha256']=digest(entry);entries.append(entry)
    return entries


def serve(*,ex,suite,persistent,send,canary,state,root,socket_root,scenario,document,implementation,names,unavailable):
    from dcatpfi_reference_host.clients import ReferenceProductClient as ProductClient,ReferencePersistentClient as PersistentProductClient
    from demoncat.runtime.vllm_ascend.worker_extension.persistent_ingress import PersistentIngress
    from dcatpfi_reference_host.session import ReferenceSession as TrustedProductSession
    from dcatpfi_tools.records import digest,export_cfe
    from dcatpfi_effect.host import MeasurementSession
    from dcatpfi_effect.transport import serve_connection
    from shared_profile_sites import config_for,resolve
    from shared_profile_control import persistent_factories
    from b1_reference_plan import socket_names as plan_sockets
    descriptors={n:resolve(n,persistent_factories()) for n in names}
    clients={}
    # Serialize frontend control, HTTP inference and measurement commands.
    lock=threading.RLock()
    for name in names:
        suite('select',mechanism=name);config=config_for(name,descriptors[name])
        if name in persistent_factories():
            def canary_run():
                persistent('canary_start');send(canary);return persistent('canary_end')
            ingress=PersistentIngress(validate_request=lambda r:None if set(r)=={'tokens'} and type(r['tokens']) is int and 0<r['tokens']<8192 else 'REQUEST_OUTSIDE_SERVICE',
                drain_backend=lambda **kw:dict(inflight=state['pending']+state['uncertain'],pending_submissions=state['pending'],aborts_completed=state['uncertain']==0))
            client=PersistentProductClient(ex,config,operator='v2-example',ingress=ingress,run_canary=canary_run,canary_request={'tokens':4},
                control_boundary=lambda owner,snapshot:persistent('boundary',dict(owner=owner,snapshot=snapshot)),timeout=120,evidence_root=root/'reference-evidence')
        else:
            client=ProductClient(ex,config,profile=name,operator='product-acceptance',run_canary=lambda:send(canary),drain=lambda:None,timeout=120,evidence_root=root/'reference-evidence')
        clients[name]=client
    # A frontend session has exactly one deployment identity. Persistent and
    # ordinary deployments retain distinct identities; never merge them.
    sessions={n:TrustedProductSession({n:c},authorize_operator=lambda uid,action:uid==0) for n,c in clients.items()}
    socket_names=plan_sockets(names+list(unavailable))
    def active_client():
        values=[s.active for s in sessions.values() if s.active is not None]
        if len(values)>1:raise ValueError('DEMO_MULTIPLE_ACTIVE_SESSIONS')
        return values[0] if values else None
    caps={name:client.capabilities() for name,client in clients.items()}
    for name,rows in caps.items():
        if len(rows)!=2 or any(r.get('mode')!='PRODUCT_REGISTERED' or not r.get('admission_record_sha256') for r in rows):
            raise ValueError('KIT_CAPABILITY_INCOMPLETE:'+name)
        if len({r.get('environment_status') for r in rows})!=1:
            raise ValueError('KIT_CAPABILITY_ENVIRONMENT_RANK_SPLIT:'+name)
    environment=next(iter(caps.values()))[0]['environment_status']
    entries=frontend_entries(document,caps,'unverified' if environment=='UNVERIFIED_ENVIRONMENT' else 'normal')
    (root/'frontend-l3.json').write_text(json.dumps(dict(records=entries),indent=2)+'\n')
    # CFE is syntax only; unverified test uses the real reference name set, while
    # live session projection makes the qualification decision.
    source_entries=[r['l3'] for r in document['records']]
    import dcatpfi_tools.registry
    metadata=json.loads(Path(dcatpfi_tools.registry.__file__).with_name('metadata.json').read_bytes())['mechanisms']
    cfe,_=export_cfe(metadata,source_entries,'PRODUCT_REGISTERED');(root/'cfe.cnf').write_text(cfe)
    def request(client,q,sampling):
        scope=client.request({'tokens':sampling['max_tokens']}) if isinstance(client,PersistentProductClient) else client.request()
        with scope:response=send(q['prompt'],sampling)
        choice=dict(response['choices'][0]);choice['prompt_token_ids']=response.get('prompt_token_ids') or choice.get('prompt_token_ids')
        return choice
    measurement=MeasurementSession(clients=clients,rpc=lambda **kw:ex.collective_rpc('dcatpfi_effect_control',kwargs=kw),send=request,
        exclusive=lambda:lock,authorize_operator=lambda peer,action:peer.get('uid')==0,implementation_sha256=implementation,operator='product-acceptance')
    def peer(sock):return struct.unpack('3i',sock.getsockopt(socket.SOL_SOCKET,socket.SO_PEERCRED,struct.calcsize('3i')))[1]
    def product_handler(name):
        session=sessions[name]
        class ProductHandler(socketserver.StreamRequestHandler):
            def handle(self):
                if peer(self.request)!=0:return
                value=json.loads(self.rfile.readline(65537))
                with (contextlib.nullcontext() if value.get('action')=='status' else lock):
                    if value.get('action')=='enable' and active_client() is not None and session.active is None:
                        result=dict(schema='demoncat.product.cli.v1',exit_code=4,error='DEPLOYMENT_OTHER_SESSION_ACTIVE')
                    else:
                        if value.get('action')=='enable' and session.active is None and value.get('mechanism')==name:suite('select',mechanism=name)
                        result=session.dispatch(value,principal=0)
                    raw=(json.dumps(dict(session=name,request=value,response=result),ensure_ascii=False)+'\n').encode()
                    path=root/'product-calls.jsonl'
                    with path.open('ab') as log:
                        offset=log.tell();log.write(raw)
                    view=result
                self.wfile.write((json.dumps(view,ensure_ascii=False)+'\n').encode())
        return ProductHandler
    def unavailable_handler(name):
        class Unavailable(socketserver.StreamRequestHandler):
            def handle(self):
                if peer(self.request)!=0:return
                self.rfile.readline(65537)
                result=dict(schema='demoncat.product.cli.v1',exit_code=4,
                    error='MECHANISM_NOT_APPLICABLE:'+name+':'+','.join(unavailable[name]),
                    qualification_granted=False)
                self.wfile.write((json.dumps(result)+'\n').encode())
        return Unavailable
    class EffectHandler(socketserver.BaseRequestHandler):
        def handle(self):serve_connection(self.request,measurement_endpoint)
    measurement_endpoint=ArchivedMeasurement(measurement,root)
    class HTTPHandler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def send_json(self,code,value):
            raw=json.dumps(value,ensure_ascii=False,allow_nan=False).encode();self.send_response(code);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
        def do_GET(self):
            if peer(self.connection)!=0:return self.send_json(403,{'error':'OPERATOR_REQUIRED'})
            with lock:
                try:
                    if self.path=='/audit':return self.send_json(200,dict(ranks=suite('audit'),formal=suite('formal_audit')))
                    if self.path=='/health':
                        statuses=[c.readiness() for c in clients.values()];ok=not any(r.get('recovery_required') for r in statuses)
                        return self.send_json(200 if ok else 503,dict(ready=ok,statuses=statuses))
                    self.send_json(404,{'error':'NOT_FOUND'})
                except Exception as error:self.send_json(503,{'error':repr(error)})
        def do_POST(self):
            if peer(self.connection)!=0:return self.send_json(403,{'error':'OPERATOR_REQUIRED'})
            if self.path!='/v1/completions':return self.send_json(404,{'error':'NOT_FOUND'})
            try:
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<=65536:raise ValueError('REQUEST_SIZE')
                payload=json.loads(self.rfile.read(length));prompt=payload.pop('prompt');payload.pop('model',None)
                if set(payload)-{'temperature','seed','max_tokens','logprobs'}:raise ValueError('DEMO_PARAMETERS')
                tokens=payload.get('max_tokens',4)
                if type(tokens)is not int or not 1<=tokens<=64:raise ValueError('DEMO_TOKENS')
                with lock:
                    client=active_client()
                    if any(c.readiness().get('recovery_required') for c in clients.values()):raise ValueError('SERVICE_RECOVERY_REQUIRED')
                    scope=(client.request({'tokens':tokens}) if isinstance(client,PersistentProductClient) else client.request()) if client else contextlib.nullcontext()
                    with scope:response=send(prompt,payload)
                self.send_json(200,response)
            except Exception as error:self.send_json(500,dict(error=repr(error)))
    servers=[];threads=[]
    try:
        for name,handler in ([(socket_names[n],product_handler(n)) for n in clients]
                            +[(socket_names[n],unavailable_handler(n)) for n in unavailable]
                            +[('effect.sock',EffectHandler),('inference.sock',HTTPHandler)]):
            path=socket_root/name
            server=socketserver.ThreadingUnixStreamServer(str(path),handler);server.daemon_threads=True;os.chmod(path,0o600)
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();servers.append(server);threads.append(thread)
        (root/'ready.json').write_text(json.dumps(dict(scenario=scenario,capabilities=caps,unavailable=unavailable,environment_status=environment,owner={n:c.identity.owner for n,c in clients.items()},socket_root=str(socket_root),product_sockets={n:str(socket_root/socket_names[n]) for n in names+list(unavailable)},registry_sha256=hashlib.sha256((root/'formal-registry.json').read_bytes()).hexdigest()),indent=2)+'\n')
        deadline=time.monotonic()+int(os.environ['KIT_WINDOW_SECONDS'])-120
        while not (root/'host-complete.json').exists():
            if time.monotonic()>deadline:raise TimeoutError('B1_HOST_DEMO_DEADLINE')
            time.sleep(1)
        result=json.loads((root/'host-complete.json').read_bytes())
        if result.get('status')!='PASSED':raise ValueError('B1_HOST_DEMO_FAILED')
        audit=suite('audit');(root/'final-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
        from dcat_smoke import validate_audit
        validate_audit(audit)
        return result
    finally:
        try:measurement.abort(principal={'uid':0})
        finally:
            for name,session in sessions.items():
                if session.active is not None:
                    (root/('emergency-clean-'+name+'.json')).write_text(json.dumps(session.dispatch(dict(schema='demoncat.product.cli.v1',action='disable'),principal=0),indent=2)+'\n')
            for server in servers:server.shutdown();server.server_close()
            for thread in threads:thread.join(5)
            for client in clients.values():
                if client.control is not None:client.control.store.suspend()
