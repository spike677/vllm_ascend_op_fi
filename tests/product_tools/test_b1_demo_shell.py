import os, shutil, socket, socketserver, subprocess, threading, unittest
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from tempfile import TemporaryDirectory

@unittest.skipUnless(os.name == 'posix' and shutil.which('curl'), 'Linux deployment curl')
class DemoHTTP(unittest.TestCase):
    def test_body_preserved_and_http_errors_rejected(self):
        source=(Path(__file__).resolve().parents[2]/'tools/legacy-cfe-bin/demo.sh').read_text()
        helper=source[source.index('http_request() {'):source.index('\nrequest() {')]
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_GET(self):
                raw=b'{"evidence":"preserved"}'
                self.send_response(500 if self.path=='/error' else 200)
                self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
        with TemporaryDirectory() as temp:
            path=Path(temp)/'http.sock';body=Path(temp)/'body.json'
            with socketserver.UnixStreamServer(str(path),Handler) as server:
                thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
                try:
                    for route,code in [('/ok',0),('/error',22)]:
                        result=subprocess.run(['/bin/sh','-c',helper+'\nhttp_request "$1" "$2"','demo',str(body),'http://localhost'+route],
                            env=dict(os.environ,DCAT_DEMO_HTTP_SOCKET=str(path)),capture_output=True)
                        self.assertEqual(result.returncode,code,result.stderr)
                        self.assertEqual(body.read_bytes(),b'{"evidence":"preserved"}')
                finally:server.shutdown();thread.join(5)
            result=subprocess.run(['/bin/sh','-c',helper+'\nhttp_request "$1" "$2"','demo',str(body),'http://localhost/ok'],
                env=dict(os.environ,DCAT_DEMO_HTTP_SOCKET=str(Path(temp)/'missing.sock')),capture_output=True)
            self.assertNotEqual(result.returncode,0)
