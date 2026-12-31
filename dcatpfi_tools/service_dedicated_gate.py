"""Admission for an isolated single-host test instance. No public control route."""
import asyncio
from contextlib import contextmanager
import hmac
import json
import os
from fault_injection.b3.bindings.config import settings
import secrets
import time

from .service_replicas import require, launch


def read_record(path):
    return json.loads(path.read_bytes())


def save(path, value):
    tmp = path.with_name('.'+path.name+'-'+secrets.token_hex(8))
    with tmp.open('xb') as stream:
        stream.write(json.dumps(value,allow_nan=False,sort_keys=True).encode())
    tmp.replace(path)


@contextmanager
def lease(folder, exclusive):
    import fcntl
    with (folder/'lease').open('rb') as stream:
        try:
            fcntl.flock(stream, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)|fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        yield True


def registered_apis(front, census):
    """Validate the runtime client roster independently of engine/Worker groups."""
    count = front['api_count']
    require(type(count) is int and (1 <= count if settings() else count in (1, 2)) and type(census['api_count']) is int
            and census['api_count'] == count, 'CLIENT_COUNT')
    roster = census['api_roster']
    expected = [0] if settings() else list(range(count))
    require(census['apis'] == expected and all(type(i) is int for i in census['apis'])
            and type(roster) is dict and all(type(i) is int for i in roster)
            and set(roster) == set(expected), 'INCOMPLETE_API_ROSTER')
    for field in ('pid', 'boot'):
        require(len({roster[i][field] for i in expected}) == len(expected), 'DUPLICATE_API')
    return expected


def check_registrations(folder, indexes):
    require({x.name for x in folder.glob('start-*')} == {'start-'+str(i) for i in indexes},
            'API_REGISTRATION_DRIFT')


ENTRY='dcatpfi_tools.service_dedicated.Middleware'
ANOMALY='anomaly_middleware.AnomalyMiddleware'


def declared_middlewares(args,pair):
    """Native serving may compose the single control entry with business middleware."""
    given=tuple(args.middleware)
    if settings():
        require(given.count(ENTRY)==1, 'PRIVATE_LOCAL_PAIR')
        return given
    require(given==(ENTRY,) or pair==('q4',2) and given==(ANOMALY,ENTRY),
            'PRIVATE_LOCAL_PAIR')
    return given


def bind_ingress(app,entry,pair):
    """Starlette installs the last CLI middleware outside earlier ones.

    Check the *built* chain before any controller starts. Pin the instances
    as well as the declarations until the lifespan ends. Site-specific
    behavior and the identity of the deployed artifact still need validation.
    """
    given=declared_middlewares(app.state.args,pair)
    if settings() or given==(ENTRY,):
        return None
    import sys
    from starlette.middleware.errors import ServerErrorMiddleware

    outer=app.middleware_stack
    business=getattr(entry,'app',None)
    module=sys.modules.get('anomaly_middleware')
    cls=getattr(module,'AnomalyMiddleware',None)
    require(type(outer) is ServerErrorMiddleware and type(entry) is Middleware
            and isinstance(cls,type) and cls.__module__=='anomaly_middleware'
            and cls.__name__=='AnomalyMiddleware' and type(business) is cls,
            'INGRESS_IMPLEMENTATION')

    def recheck():
        entries=[item.cls for item in app.user_middleware]
        require(tuple(app.state.args.middleware)==given and entries[:2]==[Middleware,cls]
                and entries.count(Middleware)==entries.count(cls)==1
                and app.middleware_stack is outer and outer.app is entry
                and entry.app is business and type(business) is cls
                and sys.modules.get('anomaly_middleware') is module
                and getattr(module,'AnomalyMiddleware',None) is cls,'INGRESS_ORDER')
    recheck()
    return recheck


class PairGate:
    """Only legacy test frontends participate in the shared file barrier."""
    def __init__(self, folder, discovery):
        self.root, self.local = folder, discovery
        self.index = discovery.front['api_index']
        self.failed = self.quarantined = False
        self.accepted = self.completed = self.inflight = 0
        self.listener = None
        self.check_ingress = None
        self.epoch = launch()
        self.reader = self.draining = None

    def abort(self, reason):
        self.failed = self.quarantined = True
        save(self.root/'isolated',dict(reason=str(reason)[:190],api=self.index))

    async def respond(self):
        last = None
        while True:
            marker = self.root/'review'
            if marker.exists():
                query = read_record(marker)
                if last != query:
                    n = self.local.engine.get_num_unfinished_requests()
                    save(self.root/f'ack-{self.index}', dict(run=self.epoch,query=query,
                        pid=os.getpid(),boot=self.local.api_boot,api=self.index,
                        unfinished=n,inflight=self.inflight,accepted=self.accepted,
                        complete=self.completed,failed=self.failed))
                    last=query
            await asyncio.sleep(.05)

    async def confirm(self, census, operation):
        if self.check_ingress is not None:
            self.check_ingress()
        if settings():
            indexes = registered_apis(self.local.front, census)
            check_registrations(self.root, indexes)
            require(not self.quarantined and not self.failed and self.index == 0
                    and census['api_roster'][0] == dict(pid=os.getpid(),boot=self.local.api_boot),
                    'LEADER_CHANGED')
            return {0:dict(api=0, clients=census['api_count'], barrier='engine_core',
                           boot=self.local.api_boot, pid=os.getpid())}
        marker = dict(run=self.epoch, operation=operation, nonce=secrets.token_hex(16))
        save(self.root/'review',marker)
        data = {}
        end = time.monotonic()+10
        apis=registered_apis(self.local.front,census)
        check_registrations(self.root,apis)
        while len(data)<len(apis):
            require(time.monotonic()<end,'API_BARRIER_TIMEOUT')
            require(not (self.root/'isolated').exists(),'API_ISOLATED')
            for i in apis:
                path = self.root/f'ack-{i}'
                if not path.exists():
                    continue
                x = read_record(path)
                if x['query'] != marker:
                    continue
                require(x['run']==self.epoch and x['api']==i and
                        dict(boot=x['boot'],pid=x['pid'])==census['api_roster'][i]
                        and not x['failed'] and x['inflight']==x['unfinished']==0
                        and x['accepted']==x['complete'], 'API_BUSY_OR_DRIFT')
                data[i]=x
            if len(data)<len(apis):
                await asyncio.sleep(.04)
        check_registrations(self.root,apis)
        if self.check_ingress is not None:
            self.check_ingress()
        return data

    async def close(self):
        if self.listener:
            await self.listener.close()
        if self.draining:
            await asyncio.shield(self.draining)
        if self.reader:
            self.reader.cancel()
            await asyncio.gather(self.reader,return_exceptions=True)


class Middleware:
    """Explicitly opted-in private service. The public inference API never handles administrative writes."""
    def __init__(self,app):
        self.app,self.gate=app,None
        self.lifespan_seen=False
        self.follower=False
        self.config = self.epoch_dir = self.binding = None
        self.isolated = False

    async def _bind_follower(self):
        # A previous boot may have died before API 0 starts. Pin only a leased epoch.
        from .service_socket import epoch_active
        while True:
            try:
                folder = self.config.directory()
                if epoch_active(folder) and self.config.directory() == folder:
                    self.epoch_dir = folder
                    return
            except (FileNotFoundError, ValueError):
                pass
            await asyncio.sleep(.02)

    async def _admitted(self):
        if self.isolated:
            return False
        if self.epoch_dir is None and self.binding is not None:
            try:
                await asyncio.wait_for(asyncio.shield(self.binding), 2)
            except asyncio.TimeoutError:
                return False
            except OSError:
                self.isolated = True
                return False
        try:
            folder = self.epoch_dir
            if folder is not None and self.config.directory() == folder:
                try:
                    (folder / 'isolated').stat()
                except FileNotFoundError:
                    if folder.is_dir():
                        return True
        except (OSError, ValueError):
            pass
        # Terminal for this frontend, including owner disappearance/replacement.
        self.isolated = True
        return False

    async def __call__(self,scope,receive,send):
        if scope['type']=='lifespan':
            require(not self.lifespan_seen,'API_RESTART')
            self.lifespan_seen=True
            self.config = config = settings()
            epoch = None
            async def startup(message):
                nonlocal epoch
                if message['type']=='lifespan.startup.complete':
                    try:
                        from .service_dedicated import start
                        require(self.gate is None,'API_RESTART')
                        if config:
                            from fault_injection.b3.bindings.config import begin
                            client = scope['app'].state.engine_client.engine_core
                            count, index = client.client_count, client.client_index
                            require(type(count) is int and 1 <= count and
                                    type(index) is int and 0 <= index < count, 'CLIENT_COUNT')
                            if index:
                                self.follower=True
                                self.binding = asyncio.create_task(self._bind_follower())
                                return await send(message)
                            epoch = begin(config)
                            self.epoch_dir = config.socket.parent / epoch
                        self.gate = await start(scope['app'],entry=self)
                    except Exception as exc:
                        await send(dict(type='lifespan.startup.failed',message=str(exc)[:300]))
                        raise
                await send(message)
            try:
                return await self.app(scope,receive,startup)
            finally:
                self.isolated = True
                if self.binding is not None:
                    self.binding.cancel()
                    await asyncio.gather(self.binding, return_exceptions=True)
                closing,self.gate=self.gate,None
                try:
                    if closing is not None:
                        await closing.close()
                finally:
                    if epoch:
                        from fault_injection.b3.bindings.config import finish
                        finish(config, epoch)
        if scope['type']=='websocket':
            return await send(dict(type='websocket.close',code=1008))
        if scope['type']!='http':
            return await self.app(scope,receive,send)
        async def denied(status):
            await send(dict(type='http.response.start', status=status, headers=[(b'content-length', b'0')]))
            await send(dict(type='http.response.body', body=b''))
        g = self.gate
        native = self.config is not None or settings() is not None
        if self.config is not None and not await self._admitted():
            return await denied(503)
        if not native and scope['method']=='GET' and scope['path'] in ('/health','/metrics','/v1/models'):
            return await self.app(scope,receive,send)
        if native:
            if self.follower:
                return await self.app(scope,receive,send)
            if not g or g.failed or g.quarantined:
                return await denied(503)
            if scope['method']!='POST' or scope['path'] not in ('/v1/chat/completions','/v1/completions'):
                return await self.app(scope,receive,send)
            # Local counters are telemetry only. The scheduler owns quiescence.
            g.accepted += 1
            g.inflight += 1
            try:
                result = await self.app(scope,receive,send)
                g.completed += 1
                return result
            finally:
                g.inflight -= 1
        if (not g or scope['method']!='POST' or scope['path']!='/v1/chat/completions'
                or not hmac.compare_digest(dict(scope['headers']).get(b'x-dcat-test',b''),
                                                          os.environ['DCAT_TESTER_KEY'].encode())):
            return await denied(403)
        # Never wait here while a control command is outstanding. The exclusive
        # driver closes its wave before switching and accounts for every reply.
        with lease(g.root,False) as acquired:
            if (not acquired or g.failed or g.quarantined or not (g.root/'open').exists()
                    or (g.root/'isolated').exists()
                    or (g.root/'hold').exists() or read_record(g.root/'open')['run']!=g.epoch):
                return await denied(503)
            g.inflight+=1
            g.accepted+=1
            ok=done=False
            async def delivered(message):
                nonlocal ok,done
                await send(message)
                if message['type']=='http.response.start':
                    ok=message['status']==200
                if message['type']=='http.response.body' and not message.get('more_body',False):
                    done=True
            try:
                if g.check_ingress is not None:
                    g.check_ingress()
                await self.app(scope,receive,delivered)
                require(ok and done,'DELIVERY')
                g.completed+=1
            except BaseException as exc:
                g.abort(exc)
                raise
            finally:
                g.inflight-=1
