"""Exercise the actual controller preflight statement on Linux TCP sockets."""
import ast
import pathlib
import socket
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent
CONTROLLERS = ('p3_roles_window.py', 'p3_daily_window.py',
               'p3_full_barrier_roles_window.py', 'p3_kv_roles_window.py')


def probe(controller, port):
    tree = ast.parse((ROOT / controller).read_bytes())
    nodes = [n for n in ast.walk(tree) if isinstance(n, ast.With)
             and any(isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute)
                     and isinstance(x.func.value, ast.Name)
                     and x.func.value.id == 'sock' and x.func.attr == 'bind'
                     for x in ast.walk(n))]
    # Select the smallest with block, excluding the outer window's context.
    node = min(nodes, key=lambda n: n.end_lineno - n.lineno)
    exec(compile(ast.Module(body=[node], type_ignores=[]), controller, 'exec'),
         {'socket': socket, 'PORT': port})


@unittest.skipUnless(sys.platform.startswith('linux'), 'Linux server socket semantics')
class PortPreflightTests(unittest.TestCase):
    def test_active_listener_is_still_refused(self):
        for controller in CONTROLLERS:
            with self.subTest(controller=controller), socket.socket() as server:
                server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                server.bind(('127.0.0.1', 0))
                server.listen()
                with self.assertRaises(OSError) as caught:
                    probe(controller, server.getsockname()[1])
                self.assertEqual(caught.exception.errno, 98)

    def test_closed_connections_do_not_block_next_window(self):
        for controller in CONTROLLERS:
            with self.subTest(controller=controller):
                with socket.socket() as server:
                    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    server.bind(('127.0.0.1', 0))
                    port = server.getsockname()[1]
                    server.listen()
                    with socket.create_connection(('127.0.0.1', port)) as client:
                        accepted, _ = server.accept()
                        accepted.close()
                        self.assertEqual(client.recv(1), b'')
                with socket.socket() as strict:
                    with self.assertRaises(OSError) as caught:
                        strict.bind(('127.0.0.1', port))
                    self.assertEqual(caught.exception.errno, 98)
                probe(controller, port)


if __name__ == '__main__':
    unittest.main()
