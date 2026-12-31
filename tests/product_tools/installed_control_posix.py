"""Run with the installed wheel on Linux. No vLLM, Torch or devices needed."""
import asyncio
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from dcatpfi_tools import service_socket as uds
from dcatpfi_tools.service_dedicated_gate import Middleware
from fault_injection.b3.bindings import config


def killed_boot():
    """Child of the test only. The parent kills it after bind/listen."""
    async def serve():
        cfg = config.settings()
        config.begin(cfg)
        node = uds.LocalControl(None)
        await node.start()
        print(cfg.directory().name, flush=True)
        await asyncio.Event().wait()
    asyncio.run(serve())


class Restart(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.path = self.root/'precision/control.sock'
        self.path.parent.mkdir()
        self.path.parent.chmod(0o755)
        self.cfg_file = self.root/'config.json'
        self.cfg_file.write_text(json.dumps(dict(model='model.json')))
        self.cfg_file.chmod(0o640)
        source = Path(__file__).resolve().parents[2]/'models/v41.model.json'
        (self.root/'model.json').write_bytes(source.read_bytes())
        self.enterContext(patch.dict(os.environ,DCAT_CONFIG=str(self.cfg_file)))
        self.cfg = config.settings()

    def stale(self):
        self.path.parent.chmod(0o700)
        folder = self.path.parent/('a'*32)
        folder.mkdir(0o700)
        (folder/'lease').touch(0o600)
        self.cfg.current.write_text(folder.name)
        with socket.socket(socket.AF_UNIX) as sock:
            sock.bind(str(self.path))
        return folder

    async def test_sigkill_same_home_and_follower(self):
        child = await asyncio.create_subprocess_exec(
            sys.executable,'-I','-B',__file__,'--owner',stdout=subprocess.PIPE)
        try:
            previous = (await asyncio.wait_for(child.stdout.readline(),10)).decode().strip()
            self.assertEqual(len(previous),32)
            self.assertEqual(stat.S_IMODE(self.path.parent.stat().st_mode),0o700)
            self.assertEqual(stat.S_IMODE(self.path.stat().st_mode),0o600)
            with self.assertRaises(FileExistsError):
                config.begin(self.cfg)
            self.assertEqual(self.cfg.directory().name,previous)
        finally:
            if child.returncode is None:
                child.kill()
            await child.wait()
        self.assertEqual(child.returncode,-signal.SIGKILL)
        self.assertTrue(self.cfg.current.exists() and self.path.exists())
        follower = Middleware(None)
        follower.config = self.cfg
        waiting = asyncio.create_task(follower._bind_follower())
        await asyncio.sleep(.05)
        self.assertIsNone(follower.epoch_dir)
        epoch = config.begin(self.cfg)
        self.addCleanup(config.finish,self.cfg,epoch)
        await asyncio.wait_for(waiting,2)
        self.assertEqual(follower.epoch_dir,self.cfg.directory())
        self.assertNotEqual(epoch,previous)
        self.assertFalse(self.path.exists())
        with self.assertRaises(FileExistsError):
            config.begin(self.cfg)
        async def status(action,payload):
            return dict(exit_code=0,action=action)
        from fault_injection.b3.service_model_manifest import service, _pin
        self.addCleanup(_pin.cache_clear)
        server = uds.LocalControl(NS(command=status,model_release=service(check_request=True).receipt))
        await server.start()
        try:
            with self.assertRaises(OSError):
                await uds.LocalControl(None).start()
            self.assertEqual((await asyncio.to_thread(uds.call,'status',{}))['action'],'status')
        finally:
            await server.close()
        config.finish(self.cfg,epoch)
        self.assertFalse(self.path.exists() or self.cfg.current.exists())

    async def test_stale_socket_and_busy_lease(self):
        folder = self.stale()
        before = self.path.lstat()
        with (folder/'lease').open('rb') as lease:
            fcntl.flock(lease,fcntl.LOCK_EX)
            with self.assertRaises(FileExistsError):
                config.begin(self.cfg)
            with self.assertRaises(FileExistsError):
                await uds.LocalControl(None).start()
            self.assertEqual(self.cfg.directory(),folder)
            self.assertTrue(os.path.samestat(before,self.path.lstat()))
        server = uds.LocalControl(None)
        await server.start()
        self.assertFalse(self.cfg.current.exists())
        await server.close()

    async def test_live_listener_without_lock_and_unrelated_files(self):
        folder = self.stale()
        self.path.unlink()
        with socket.socket(socket.AF_UNIX) as sock:
            sock.bind(str(self.path))
            sock.listen()
            with self.assertRaises(FileExistsError):
                config.begin(self.cfg)
            self.assertEqual(self.cfg.directory(),folder)
            self.assertTrue(self.path.exists())
        self.path.unlink()
        self.path.write_bytes(b'not a socket')
        with self.assertRaisesRegex(ValueError,'SOCKET_OWNER'):
            config.begin(self.cfg)
        self.assertEqual(self.path.read_bytes(),b'not a socket')
        self.path.unlink()
        self.path.symlink_to(self.cfg_file)
        with self.assertRaises(ValueError):
            config.begin(self.cfg)
        self.assertTrue(self.path.is_symlink())

    def test_configuration_ownership(self):
        if os.geteuid()==0:
            os.chown(self.cfg_file,65534,65534)
            self.cfg_file.chmod(0o664)
            config._load.cache_clear()
            self.assertEqual(config._load(self.cfg_file).digest,self.cfg.digest)
        self.cfg_file.chmod(0o666)
        config._load.cache_clear()
        with self.assertRaisesRegex(ValueError,'CONFIG_OWNER'):
            config._load(self.cfg_file)


if __name__ == '__main__':
    if sys.argv[1:] == ['--owner']:
        killed_boot()
    else:
        unittest.main()
