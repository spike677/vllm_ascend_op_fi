"""Local orchestration only. The owner supplies snapshots and generation-scoped actions."""
from dataclasses import dataclass
from threading import Event, Lock, Thread


class WindowStopped(RuntimeError):
    pass


@dataclass(frozen=True)
class Mapping:
    container: str
    major: int
    minor: int | None  # None means the whole device class.
    running: bool = True
    open_count: int = 0
    compute: bool = False


def conflicts(rows, owner, devices):
    """Use the full container identity and actual device numbers, filtering passive grants."""
    if not owner or not devices:
        raise ValueError('WINDOW_IDENTITY')
    found = set()
    for row in rows:
        if (not row.container or type(row.running) is not bool or type(row.major) is not int
                or type(row.compute) is not bool or type(row.open_count) is not int or row.open_count < 0
                or row.major < 0 or row.minor is not None and
                (type(row.minor) is not int or row.minor < 0)):
            raise ValueError('WINDOW_MAPPING_UNKNOWN')
        if row.running and (row.open_count or row.compute) and row.container != owner and any(
                row.major == major and row.minor in (None, minor) for major, minor in devices):
            found.add(row.container)
    return sorted(found)


class WindowGuard:
    """Serialize admission and clean. The monitor latches stop before waiting for an issuer.

    scan returns an authoritative inventory, including actual device handles and compute PIDs.
    issue starts one generation and returns its handle after acknowledgement.
    clean must check the receipt for that handle. leave drains/exits the owned
    window and verifies release, including on an ambiguous issue or clean error.
    """
    def __init__(self, owner, devices, *, scan, issue, clean, leave):
        self.owner, self.devices = owner, frozenset(devices)
        if not owner or not self.devices or any(type(n) is not int or n < 0
                                               for pair in self.devices for n in pair):
            raise ValueError('WINDOW_IDENTITY')
        self.scan, self._issue, self._clean, self._leave = scan, issue, clean, leave
        self.stopped, self.closed = Event(), Event()
        self._serial = Lock()
        self._latch = Lock()
        self._active = self.reason = self.failure = self._monitor = None

    def _inspect(self):
        try:
            overlap = conflicts(self.scan(), self.owner, self.devices)
        except Exception as exc:
            self._stop('WINDOW_MAPPING_UNKNOWN', exc)
        else:
            if overlap:
                self._stop('WINDOW_MAPPING_CONFLICT:' + ','.join(overlap))

    def _stop(self, reason, error=None):
        with self._latch:
            if not self.stopped.is_set():
                self.reason, self.failure = reason, error
                self.stopped.set()

    def _finish(self):
        if self._active is not None:
            handle, self._active = self._active, None
            try:
                if self._clean(handle) is not True:
                    raise WindowStopped('WINDOW_CLEAN_UNCONFIRMED')
            except Exception as exc:
                self._stop('WINDOW_CLEAN_FAILED', exc)
                self.failure = self.failure or exc

    def _exit(self):
        if not self.closed.is_set():
            self._finish()
            try:
                if self._leave() is not True:
                    raise WindowStopped('WINDOW_RELEASE_UNCONFIRMED')
            except Exception as exc:
                self.failure = self.failure or exc
            finally:
                self.closed.set()

    def poll(self):
        if not self.stopped.is_set():
            self._inspect()
        if self.stopped.is_set():
            with self._serial:
                self._exit()
            return False
        return True

    def inject(self, *args, **kwargs):
        with self._serial:
            if not self.stopped.is_set():
                self._inspect()
            if self.stopped.is_set():
                self._exit()
                raise WindowStopped(self.reason) from self.failure
            if self._active is not None:
                raise WindowStopped('WINDOW_GENERATION_ACTIVE')
            try:
                self._active = self._issue(*args, **kwargs)
                if self._active is None:
                    raise WindowStopped('WINDOW_GENERATION_UNKNOWN')
            except BaseException as exc:
                self._stop('WINDOW_ISSUE_FAILED', exc)
                self._exit()
                raise
            if self.stopped.is_set():
                self._exit()
                raise WindowStopped(self.reason) from self.failure
            return self._active

    def clean(self, handle):
        with self._serial:
            if not self.closed.is_set():
                if handle is None or handle is not self._active:
                    raise WindowStopped('WINDOW_STALE_GENERATION')
                self._finish()
                if self.stopped.is_set():
                    self._exit()
            if self.failure:
                raise WindowStopped(self.reason) from self.failure

    def start(self, interval):
        if not 0 < interval < float('inf') or self._monitor is not None or not self.poll():
            raise WindowStopped(self.reason or 'WINDOW_MONITOR')
        def watch():
            while not self.stopped.wait(interval) and self.poll():
                pass
        self._monitor = Thread(target=watch, name='device-window-guard')
        self._monitor.start()
        return self

    def close(self):
        self._stop('WINDOW_CLOSED')
        with self._serial:
            self._exit()
        if self._monitor is not None:
            self._monitor.join()
        if self.failure:
            raise WindowStopped(self.reason) from self.failure
