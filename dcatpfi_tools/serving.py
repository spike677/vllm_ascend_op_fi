"""Deployment-owned Unix service using installed product clients and fixed routing."""
import contextlib,hashlib,json,os,socket,socketserver,struct,threading,time
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from .measurement_archive import ArchivedMeasurement


def frontend_entries(document,caps,scenario):
    from copy import deepcopy
    from dcatpfi_tools.records import digest
    if scenario=='unverified':return []
    entries=[]
    for name,rows in caps.items():
        if scenario=='acceptance':
            metadata=json.loads(Path(__file__).with_name('metadata.json').read_bytes())['mechanisms']
            meta=next(m for m in metadata if m['mechanism']==name)
            if not rows or any(r.get('mode')!='PRODUCT_ACCEPTANCE_ONLY' or r.get('product_qualified') is not False for r in rows):
                raise ValueError('HOST_ACCEPTANCE_CAPABILITY_REQUIRED')
            entry=dict(mechanism=name,class_id=meta['class_id'],implementation_status='CPU_PASSED',
                mode='PRODUCT_ACCEPTANCE_ONLY',applicability='ACCEPTANCE_REQUIRED',
                deployment_identity='LIVE_ACCEPTANCE_ONLY',deployment_sha256=rows[0]['registration_sha256'],
                implementation_sha256=document['implementation_sha256'],range=deepcopy(rows[0]['range']))
            entry['registration_sha256']=digest(entry);entries.append(entry);continue
        if rows[0].get('environment_status')=='UNVERIFIED_ENVIRONMENT':continue
        record=next(r for r in document['records'] if r['l3']['mechanism']==name)
        entry=deepcopy(record['l3']);entry.pop('registration_sha256')
        entry.update(deployment_sha256=rows[0]['registration_sha256'],deployment_id=rows[0]['registration_sha256'],
            admission_record_sha256=rows[0]['admission_record_sha256'],
            validated_range=deepcopy(record['environment']['range']),range=deepcopy(rows[0]['range']))
        entry['registration_sha256']=digest(entry);entries.append(entry)
    return entries


def serve(*,ex,suite,persistent,send,canary,state,root,socket_root,scenario,document,implementation,names,profile,product_operator,persistent_operator):
    from .reference_host.clients import ReferenceProductClient as ProductClient,ReferencePersistentClient as PersistentProductClient
    from demoncat.runtime.vllm_ascend.worker_extension.persistent_ingress import PersistentIngress
    from .reference_host.session import ReferenceSession as TrustedProductSession
    from dcatpfi_tools.records import digest,export_cfe
    from dcatpfi_effect.host import MeasurementSession
    from dcatpfi_effect.transport import serve_connection
    from .serving_config import config_for,descriptors_for,persistent_names
    descriptors=descriptors_for(names,profile) if names else {}
    tp=state.get('tp',2);unavailable=state.get('unavailable',{})
    from .observations import Observations
    observations=state.get('observations') or Observations(root)
    direct_api=state.get('direct_api') is True
    scheduler_control=state.get('scheduler_control')
    if direct_api and scheduler_control is None:raise ValueError('DIRECT_API_REAL_SCHEDULER_CONTROL_REQUIRED')
    def canary_send(prompt,sampling=None):
        with observations.scope(origin='canary'):
            observations.event('金丝雀校验请求')
            return send(prompt,sampling)
    clients={}
    from .capability_cache import CapabilityCache,DisplayExecutor,live_identity
    original_executor=ex
    ex=DisplayExecutor(original_executor)
    capability_cache=CapabilityCache(ex,lambda:live_identity(original_executor,root/'formal-registry.json',product_operator,tp))
    # Serialize frontend control, HTTP inference and measurement commands.
    lock=threading.RLock()
    for name in names:
        suite('select',mechanism=name);config=config_for(name,descriptors[name])
        if name in persistent_names():
            def canary_run():
                persistent('canary_start');canary_send(canary);return persistent('canary_end')
            ingress=PersistentIngress(validate_request=lambda r:None if set(r)=={'tokens'} and type(r['tokens']) is int and 0<r['tokens']<8192 else 'REQUEST_OUTSIDE_SERVICE',
                drain_backend=lambda **kw:dict(inflight=state['pending']+state['uncertain'],pending_submissions=state['pending'],aborts_completed=state['uncertain']==0))
            client=PersistentProductClient(ex,config,operator=persistent_operator,ingress=ingress,run_canary=canary_run,canary_request={'tokens':4},
                control_boundary=lambda owner,snapshot:persistent('boundary',dict(owner=owner,snapshot=snapshot)),timeout=120,evidence_root=root/'reference-evidence')
        else:
            canary_call=(lambda:canary_send(canary,dict(temperature=.8))) if name=='external.row24_exponential_noise' else (lambda:canary_send(canary))
            client=ProductClient(ex,config,profile=name,operator=product_operator,run_canary=canary_call,drain=lambda:None,timeout=120,evidence_root=root/'reference-evidence')
        clients[name]=client
    # A frontend session has exactly one deployment identity. Persistent and
    # ordinary deployments retain distinct identities; never merge them.
    sessions={n:TrustedProductSession({n:c},authorize_operator=lambda uid,action:uid==0,capability_cache=capability_cache) for n,c in clients.items()}
    from .unavailable_session import UnavailableSession
    mode='PRODUCT_ACCEPTANCE_ONLY' if scenario=='acceptance' else 'PRODUCT_REGISTERED'
    sessions.update({n:UnavailableSession(item,deployment_sha256=state['availability_deployment_sha256'],mode=mode)
                     for n,item in unavailable.items()})
    socket_names={n:'product-'+str(i)+'.sock' for i,n in enumerate(sessions)}
    def active_client():
        values=[s.active for s in sessions.values() if s.active is not None]
        if len(values)>1:raise ValueError('DEMO_MULTIPLE_ACTIVE_SESSIONS')
        return values[0] if values else None
    caps=capability_cache.warm(clients)
    for name,rows in caps.items():
        if scenario=='acceptance':
            if len(rows)!=tp or any(r.get('mode')!='PRODUCT_ACCEPTANCE_ONLY' or r.get('product_qualified') is not False for r in rows):
                raise ValueError('HOST_ACCEPTANCE_CAPABILITY_REQUIRED:'+name)
            continue
        if (len(rows)!=tp or len({r.get('environment_status') for r in rows})!=1
                or any(r.get('mode')!='PRODUCT_REGISTERED' or r.get('environment_status') not in ('VERIFIED_ENVIRONMENT','UNVERIFIED_ENVIRONMENT')
                       or r.get('product_qualified')!=(r.get('environment_status')=='VERIFIED_ENVIRONMENT')
                       or not r.get('admission_record_sha256') for r in rows)):
            raise ValueError('B1_CAPABILITIES_ENVIRONMENT_FAILED:'+name+':'+json.dumps(rows))
    entries=frontend_entries(document,caps,scenario)
    (root/'frontend-l3.json').write_text(json.dumps(dict(records=entries,deployment_profile=profile),indent=2)+'\n')
    # CFE is syntax only; unverified test uses the real reference name set, while
    # live session projection makes the qualification decision.
    source_entries=entries if scenario=='acceptance' else [r['l3'] for r in document['records']]
    import dcatpfi_tools.registry
    metadata=json.loads(Path(dcatpfi_tools.registry.__file__).with_name('metadata.json').read_bytes())['mechanisms']
    cfe,_=export_cfe(metadata,source_entries,mode);(root/'cfe.cnf').write_text(cfe)
    def request(client,q,sampling):
        scope=client.request({'tokens':sampling['max_tokens']}) if isinstance(client,PersistentProductClient) else client.request()
        with observations.scope(mechanism=client.config.mechanism,origin='measurement'):
            with scope:response=send(q['prompt'],sampling)
        choice=dict(response['choices'][0]);choice['prompt_token_ids']=response.get('prompt_token_ids') or choice.get('prompt_token_ids')
        return choice
    measurement=MeasurementSession(clients=clients,rpc=lambda **kw:ex.collective_rpc('dcatpfi_effect_control',kwargs=kw),send=request,
        exclusive=lambda:lock,authorize_operator=lambda peer,action:peer.get('uid')==0,implementation_sha256=implementation,operator=product_operator,expected_mode=mode)
    def peer(sock):return struct.unpack('3i',sock.getsockopt(socket.SOL_SOCKET,socket.SO_PEERCRED,struct.calcsize('3i')))[1]
    def product_handler(name):
        session=sessions[name]
        class ProductHandler(socketserver.StreamRequestHandler):
            def handle(self):
                if peer(self.request)!=0:return
                value=json.loads(self.rfile.readline(65537))
                if name in unavailable:
                    self.wfile.write((json.dumps(session.dispatch(value,principal=0),ensure_ascii=False)+'\n').encode())
                    return
                with observations.scope(mechanism=name), (contextlib.nullcontext() if value.get('action')=='status' else lock):
                    action=value.get('action');observations.event('控制开始:'+str(action))
                    if action=='enable' and active_client() is None:observations.reset(name)
                    if action=='enable' and active_client() is not None:
                        error='PRODUCT_SESSION_ALREADY_ACTIVE' if session.active is not None else 'DEPLOYMENT_OTHER_SESSION_ACTIVE'
                        result=scheduler_control.unchanged_refusal(error) if direct_api else dict(schema='demoncat.product.cli.v1',exit_code=4,error=error)
                    else:
                        def select_inactive():
                            if action=='enable' and session.active is None and value.get('mechanism')==name:suite('select',mechanism=name)
                        def dispatch_control():return session.dispatch(value,principal=0)
                        def refusal_proof():
                            client=clients[name]
                            if client.bound or client.enabled or client.readiness().get('recovery_required'):return False
                            # Local flags alone cannot prove what timed-out ranks did.
                            rows=suite('audit')
                            if (type(rows)is not list or sorted(r.get('rank',-1) for r in rows)!=list(range(tp))
                                or any(any(type(r.get(k))is not int or r[k]!=0 for k in ('leases','owners','bindings','wrappers')) for r in rows)):return False
                            restored=client.recovery or {}
                            never_attached=client.control is None
                            if not never_attached and not all(restored.get(k)is True for k in ('restored','bytes_restored','resources_zero')):return False
                            return dict(state_unchanged=never_attached,all_rank_idle=rows,restoration=restored)
                        if direct_api:
                            result=scheduler_control.dispatch(action,dispatch_control,safe_refusal=refusal_proof,preflight=select_inactive)
                        else:
                            select_inactive();result=dispatch_control()
                    if direct_api and (result.get('scheduler_paused') or result.get('pause_uncertain')):
                        result['recovery_action']='clean' if session.active is not None else 'restart_service'
                    if action=='enable' and result.get('exit_code')==0 and (result.get('result') or {}).get('enabled') is True:
                        observations.enabled(name,clients[name].identity.owner)
                    result['presentation']=observations.view(name,clients[name])
                    if direct_api:
                        view=clients[name].status()
                        result['presentation'].update(request_counts={'business':view.get('injected_requests')},
                            request_count_basis='WORKER_ACTUAL_INJECTION_REQUESTS; ALL_RANK_COUNT_AGREEMENT')
                    if action=='disable' and result.get('exit_code')==0:
                        try:result['audit']=observations.archive_audit(dict(ranks=suite('audit'),formal=suite('formal_audit')))
                        except Exception as error:result['audit_error']=str(error)
                    observations.event('控制结束:'+str(action),exit_code=result.get('exit_code'))
                    raw=(json.dumps(dict(session=name,request=value,response=result),ensure_ascii=False)+'\n').encode()
                    path=root/'product-calls.jsonl'
                    with path.open('ab') as log:
                        offset=log.tell();log.write(raw)
                    view=result
                self.wfile.write((json.dumps(view,ensure_ascii=False)+'\n').encode())
        return ProductHandler
    class EffectHandler(socketserver.BaseRequestHandler):
        def handle(self):serve_connection(self.request,measurement_endpoint)
    class ObservedMeasurement(ArchivedMeasurement):
        def command(self,action,name,**kwargs):
            with observations.scope(mechanism=name,origin='measurement'):
                observations.event('测量开始:'+action)
                result=super().command(action,name,**kwargs)
                observations.event('测量结束:'+action)
                return result
    measurement_endpoint=ObservedMeasurement(measurement,root)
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
                        if direct_api:ok=ok and not scheduler_control.uncertain and not scheduler_control._paused()
                        return self.send_json(200 if ok else 503,dict(ready=ok,statuses=statuses))
                    self.send_json(404,{'error':'NOT_FOUND'})
                except Exception as error:self.send_json(503,{'error':repr(error)})
        def do_POST(self):
            if peer(self.connection)!=0:return self.send_json(403,{'error':'OPERATOR_REQUIRED'})
            if direct_api:return self.send_json(404,{'error':'USE_VLLM_BUSINESS_API','api_base':state['api_base']})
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
                    with observations.scope(mechanism=client.config.mechanism if client else None,origin='business'):
                        with scope:response=send(prompt,payload)
                if self.headers.get('Accept')=='text/plain':
                    raw='\n'.join(choice['text'] for choice in response['choices']).encode('utf8')
                    self.send_response(200);self.send_header('Content-Type','text/plain; charset=utf-8')
                    self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
                else:self.send_json(200,response)
            except Exception as error:self.send_json(500,dict(error=repr(error)))
    from .fixed_inference import prepare as prepare_inference, release as release_inference
    from .service_index import private_path
    servers=[];threads=[];published=None;inference_identity=None
    inference_path=None if direct_api else prepare_inference()
    try:
        http_name='control-status.sock' if direct_api else 'inference.sock'
        for name,handler in [(socket_names[n],product_handler(n)) for n in sessions]+[('effect.sock',EffectHandler),(http_name,HTTPHandler)]:
            path=inference_path if name=='inference.sock' else socket_root/name
            server=socketserver.ThreadingUnixStreamServer(str(path),handler);server.daemon_threads=True;os.chmod(path,0o600)
            if name=='inference.sock':inference_identity=private_path(path,socket=True)
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();servers.append(server);threads.append(thread)
        from .service_index import publish
        published=publish({n:socket_root/socket_names[n] for n in sessions},root/'frontend-l3.json',
                          endpoints={'effect':socket_root/'effect.sock',**(
                              {'control_status':socket_root/http_name} if direct_api else {'inference':inference_path})})
        (root/'ready.json').write_text(json.dumps(dict(scenario=scenario,capabilities=caps,unavailable=unavailable,
            business_api=state.get('api_base') if direct_api else str(inference_path),
            inference_transport='DIRECT_VLLM_HTTP' if direct_api else 'HOST_UNIX_PROXY',
            owner={n:c.identity.owner for n,c in clients.items()},socket_root=str(socket_root),
            product_sockets={n:str(socket_root/socket_names[n]) for n in sessions},
            registry_sha256=hashlib.sha256((root/'formal-registry.json').read_bytes()).hexdigest()),indent=2)+'\n')
        observations.event('故障控制已就绪',profile=profile,ranks=list(range(tp)),available=len(caps),unavailable=len(unavailable))
        print('故障控制已就绪；profile='+profile+'；已响应rank='+','.join(map(str,range(tp)))+'；可用机制='+str(len(caps)),flush=True)
        print('日志：'+str(observations.path)+'；完整就绪原件：'+str(root/'ready.json'),flush=True)
        while not (root/'host-complete.json').exists():
            time.sleep(1)
        result=json.loads((root/'host-complete.json').read_bytes())
        if result.get('status')!='PASSED':raise ValueError('B1_HOST_DEMO_FAILED')
        audit=suite('audit');(root/'final-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
        if any(any(r.get(k)!=0 for k in ('leases','owners','bindings','wrappers')) for r in audit):
            raise ValueError('HOST_FINAL_RESOURCES_NOT_ZERO')
        return result
    finally:
        try:measurement.abort(principal={'uid':0})
        finally:
            for name,session in sessions.items():
                if session.active is not None:
                    callback=lambda:session.dispatch(dict(schema='demoncat.product.cli.v1',action='disable'),principal=0)
                    result=(scheduler_control.dispatch('disable',callback,safe_refusal=lambda:False)
                            if direct_api else callback())
                    (root/('emergency-clean-'+name+'.json')).write_text(json.dumps(result,indent=2)+'\n')
            if published is not None:
                from .service_index import unpublish
                unpublish(published)
            for server in servers:server.shutdown();server.server_close()
            for thread in threads:thread.join(5)
            if inference_identity is not None:release_inference(inference_identity)
            for client in clients.values():
                if client.control is not None:client.control.store.suspend()
