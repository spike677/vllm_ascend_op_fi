"""One local administrative endpoint per engine, outside the inference route tree."""
import asyncio
from contextlib import contextmanager, ExitStack
import json
import os
from pathlib import Path
import socket
import stat
import struct

MAX_REQUEST = 16384
MAX_RESPONSE = 8 << 20


def address():
    from fault_injection.b3.bindings.config import settings
    cfg = settings()
    raw = cfg.socket if cfg else os.environ.get('DCAT_SERVICE_SOCKET', '')
    path = Path(raw)
    if not raw or not path.is_absolute() or path.resolve() != path or not path.name:
        raise ValueError('SERVICE_LOCAL_SOCKET_REQUIRED')
    folder = path.parent.stat()
    if not stat.S_ISDIR(folder.st_mode) or folder.st_uid != os.geteuid() or folder.st_mode & 0o077:
        raise ValueError('SERVICE_PRIVATE_DIRECTORY_REQUIRED')
    return path


# Native API 0 owns the boot lease from publication through shutdown, including
# discovery before bind. A killed process drops the kernel lock automatically.
_epochs = {}


def own_epoch(folder, marker):
    with ExitStack() as stack:
        lease = stack.enter_context((folder / 'lease').open('xb'))
        if os.name == 'posix':
            import fcntl
            os.fchmod(lease.fileno(), 0o600)
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Link a complete marker without overwriting a concurrent publisher.
        source = folder / '.epoch'
        source.write_text(folder.name, encoding='ascii')
        os.link(source, marker)
        source.unlink()
        if os.name == 'posix':
            _epochs[folder] = stack.pop_all()


def release_epoch(folder):
    owner = _epochs.pop(folder, None)
    if owner is not None:
        owner.close()


def epoch_active(folder):
    if os.name != 'posix':
        return True
    import fcntl
    with (folder / 'lease').open('rb') as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def _owned(path, kind):
    try:
        node = path.lstat()
    except FileNotFoundError:
        return None
    if not kind(node.st_mode) or node.st_uid != os.geteuid():
        raise ValueError('SERVICE_SOCKET_OWNER')
    return node


def _unlink_same(path, node):
    if not os.path.samestat(node, path.lstat()):
        raise ValueError('SERVICE_SOCKET_OWNER')
    path.unlink()


@contextmanager
def control_slot(path, *, publishing=False):
    """Serialize stale-owner checks with publication and bind/listen."""
    if os.name != 'posix':
        yield
        return
    import fcntl
    from fault_injection.b3.bindings.config import epoch_directory
    with ExitStack() as stack:
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        stack.callback(os.close, fd)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        parent = os.fstat(fd)
        if (parent.st_uid != os.geteuid() or path.resolve() != path or
                not os.path.samestat(parent, path.parent.stat())):
            raise ValueError('SERVICE_PRIVATE_DIRECTORY_REQUIRED')
        if parent.st_mode & 0o077:
            # Never privatize a shared sticky directory (e.g. /tmp) or the root.
            if not publishing or parent.st_mode & stat.S_ISVTX or path.parent == path.parent.parent:
                raise ValueError('SERVICE_PRIVATE_DIRECTORY_REQUIRED')
            os.fchmod(fd, 0o700)
        marker = path.with_name('.' + path.name + '.run')
        old = _owned(marker, stat.S_ISREG)
        node = _owned(path, stat.S_ISSOCK)
        if old is not None:
            folder = epoch_directory(marker)
            if not publishing and folder in _epochs and node is None:
                # API 0 is binding the very epoch it holds.
                yield
                return
            if _owned(folder, stat.S_ISDIR) is None or _owned(folder/'lease', stat.S_ISREG) is None:
                raise ValueError('SERVICE_SOCKET_OWNER')
            lease = stack.enter_context((folder / 'lease').open('rb'))
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise FileExistsError('SERVICE_CONTROL_LEASE_ACTIVE') from exc
        if node is not None:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
                probe.settimeout(1)
                try:
                    probe.connect(str(path))
                except ConnectionRefusedError:
                    _unlink_same(path, node)
                except FileNotFoundError:
                    pass
                else:
                    raise FileExistsError('SERVICE_CONTROL_LISTENER_ACTIVE')
        if old is not None:
            _unlink_same(marker, old)
        yield


def peer(sock):
    # Linux credentials are supplied by the kernel, never by the client JSON.
    if not hasattr(socket, 'SO_PEERCRED') or sock is None:
        raise ValueError('SERVICE_SOCKET_PEER')
    _, uid, _ = struct.unpack('3i', sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize('3i')))
    if uid != os.geteuid():
        raise ValueError('SERVICE_SOCKET_PEER')


class ReplyLost(ValueError):
    """A mutation has left the client but no usable response arrived."""


def call(action, payload):
    path = address()
    node = path.lstat()
    if not stat.S_ISSOCK(node.st_mode) or node.st_uid != os.geteuid() or stat.S_IMODE(node.st_mode) != 0o600:
        raise ValueError('SERVICE_SOCKET_OWNER')
    from fault_injection.b3.service_model_manifest import service
    selected=service(check_request=True)
    body=dict(action=action,payload=payload)
    if selected is not None:
        body['model_release']=selected.receipt
    wire = json.dumps(body, allow_nan=False).encode()+b'\n'
    if len(wire) > MAX_REQUEST:
        raise ValueError('SERVICE_CONTROL_REQUEST_SIZE')
    sent = False
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(600)
            sock.connect(str(path))
            if action == 'effect':
                peer(sock)
                if not os.path.samestat(node, path.lstat()):
                    raise ValueError('SERVICE_SOCKET_OWNER')
            # Keep connect and send bounded. A reply may require checkpoint IO.
            wait=600
            if action in ('enable','clean') and isinstance(payload,dict):
                from fault_injection.b3.bindings.config import settings
                from fault_injection.b3.service_catalogue import mutation_timeout
                owner = payload if action == 'enable' else payload.get('expected')
                if isinstance(owner,dict):
                    wait = mutation_timeout(owner.get('name'),wait,native=settings() is not None)
            sock.sendall(wire)
            sent = True
            if wait is None:
                sock.settimeout(None)
            with sock.makefile('rb') as reply:
                raw = reply.readline(MAX_RESPONSE+1)
                if len(raw)>MAX_RESPONSE or not raw.endswith(b'\n'):
                    raise ValueError('SERVICE_INCOMPLETE_REPLY_CHECK_STATUS')
                try:
                    result = json.loads(raw)
                except (ValueError, RecursionError) as exc:
                    raise ValueError('SERVICE_UNKNOWN_REPLY_CHECK_STATUS') from exc
                if not isinstance(result, dict) or type(result.get('exit_code')) is not int:
                    raise ValueError('SERVICE_UNKNOWN_REPLY_CHECK_STATUS')
                if result.get('code') in ('SERVICE_EP_PAGES_V1','SERVICE_EP_ROUTE_PAGES_V1'):
                    from .service_ep_wire import read_pages
                    return read_pages(reply,action,result,MAX_RESPONSE)
                return result
    except Exception as exc:
        if sent and action in ('enable', 'clean'):
            raise ReplyLost(str(exc) or type(exc).__name__) from exc
        raise


class LocalControl:
    def __init__(self, controller):
        self.controller = controller
        self.server = self.node = None
        self.closing = False
        self.handlers = set()

    async def start(self):
        if self.server or self.closing:
            raise RuntimeError('SERVICE_DUPLICATE_LISTENER')
        self.path = address()
        # Do not let the event loop unlink a different controller's socket on bind.
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            with control_slot(self.path):
                sock.bind(str(self.path))
                self.node = self.path.lstat()
                self.path.chmod(0o600)
                sock.setblocking(False)
                sock.listen()
            self.server = await asyncio.start_unix_server(self.handle, sock=sock, limit=MAX_REQUEST)
        except BaseException:
            sock.close()
            self.remove_owned()
            raise

    def remove_owned(self):
        if self.node is None:
            return
        try:
            if os.path.samestat(self.node, self.path.lstat()):
                self.path.unlink()
        except FileNotFoundError:
            pass
        self.node = None

    async def close(self):
        self.closing = True
        try:
            if self.server:
                self.server.close()
                await self.server.wait_closed()
            if self.handlers:
                await asyncio.gather(*tuple(self.handlers), return_exceptions=True)
        finally:
            self.remove_owned()

    async def handle(self, reader, writer):
        task = asyncio.current_task()
        self.handlers.add(task)
        try:
            try:
                data = await asyncio.wait_for(reader.readline(), 8)
                body = json.loads(data)
                if isinstance(body,dict) and body.get('action') == 'effect':
                    peer(writer.get_extra_info('socket'))
                    node = self.path.lstat()
                    if (not os.path.samestat(self.node, node) or stat.S_IMODE(node.st_mode) != 0o600
                            or node.st_uid != os.geteuid()):
                        raise ValueError('SERVICE_SOCKET_OWNER')
                if (not data.endswith(b'\n') or len(data) > MAX_REQUEST or not isinstance(body, dict)
                        or set(body) not in ({'action','payload'},{'action','payload','model_release'})
                        or not isinstance(body['action'],str)
                        or not isinstance(body['payload'],dict)):
                    raise ValueError('SERVICE_BAD_COMMAND')
            except (ValueError, asyncio.TimeoutError, RecursionError):
                reply = dict(exit_code=4, code='SERVICE_BAD_COMMAND', state_unchanged=True)
            else:
                from fault_injection.b3.service_model_manifest import encode
                release=getattr(self.controller,'model_release',None)
                if (('model_release' in body)!=(release is not None)
                        or (release is not None and (not isinstance(body['model_release'],dict)
                            or body['model_release']!=release or encode(body['model_release'])!=encode(release)))):
                    reply=dict(exit_code=4,code='SERVICE_MODEL_RELEASE',state_unchanged=True)
                elif self.closing:
                    reply = dict(exit_code=4, code='SERVICE_STOPPING', state_unchanged=True)
                else:
                    # A client disconnect must not cancel a switch mid-transaction.
                    reply = await self.controller.command(body['action'], body['payload'])
            wire = json.dumps(reply, allow_nan=False, separators=(',', ':')).encode()+b'\n'
            chunks = [wire]
            if len(wire)>MAX_RESPONSE:
                chunks = [b'{"exit_code":5,"code":"SERVICE_RESPONSE_LIMIT_CHECK_STATUS"}\n']
                held=(getattr(self.controller,'resident',False) is True
                      and body['action']=='status' and 'resident_reads' in reply)
                # The controller lock has been released. Read the generation
                # carried by this reply, never a later active mechanism.
                bound=(reply.get('active_key') or {}) if body['action']=='status' else reply.get('evidence',{})
                names=getattr(self.controller,'route_names',())
                routing=((getattr(self.controller,'ep_routing',False) is True
                          and getattr(self.controller,'ep_layers',False) is False)
                         or (isinstance(bound,dict) and isinstance(names,(tuple,frozenset))
                             and bound.get('name') in names))
                if ((getattr(self.controller,'ep_layers',False) is True or held or routing)
                        and (getattr(self.controller,'pair',None)==('q4',2)
                             or getattr(self.controller,'combined',False) is True)
                        and body['action'] in ('status','clean') and reply.get('exit_code')==0):
                    from .service_ep_wire import segments
                    try:
                        chunks = segments(body['action'],wire,MAX_RESPONSE,routing=routing)
                    except (ValueError,KeyError,TypeError,IndexError,OverflowError):
                        pass  # preserve the existing limit response on incomplete evidence
            async def send():
                for chunk in chunks:
                    writer.write(chunk)
                    await writer.drain()
            await asyncio.wait_for(send(), 10)
        except (OSError, asyncio.TimeoutError):
            pass
        finally:
            writer.close()
            self.handlers.discard(task)
