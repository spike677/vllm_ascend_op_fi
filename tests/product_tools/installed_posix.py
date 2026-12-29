"""POSIX-only checks staged beside image_check in the device-free reference image."""
import asyncio
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from dcatpfi_tools import service_socket as uds


class Control(unittest.IsolatedAsyncioTestCase):
    async def test_lifecycle(self):
        async def invoke(action, payload):
            return dict(exit_code=0, action=action, payload=payload)

        with TemporaryDirectory() as root:
            path = Path(root).resolve() / 'control.sock'
            with patch.dict(os.environ, DCAT_SERVICE_SOCKET=str(path)):
                listener = uds.LocalControl(SimpleNamespace(command=invoke))
                await listener.start()
                try:
                    with self.assertRaises(OSError):
                        await uds.LocalControl(None).start()
                    self.assertEqual(path.stat().st_mode & 0o777, 0o600)
                    reply = await asyncio.to_thread(uds.call, 'status', {})
                    self.assertEqual(reply['action'], 'status')
                    bad = await asyncio.to_thread(uds.call, 'status', 'bad')
                    self.assertEqual(bad['exit_code'], 4)
                finally:
                    await listener.close()
                self.assertFalse(path.exists())
                path.parent.chmod(0o755)
                with self.assertRaisesRegex(ValueError, 'PRIVATE_DIRECTORY'):
                    uds.address()

    async def test_changed_owner(self):
        with TemporaryDirectory() as root:
            path = Path(root).resolve() / 'control.sock'
            with patch.dict(os.environ, DCAT_SERVICE_SOCKET=str(path)):
                listener = uds.LocalControl(None)
                await listener.start()
                try:
                    path.unlink()
                    path.write_bytes(b'new owner')
                finally:
                    await listener.close()
                self.assertEqual(path.read_bytes(), b'new owner')
