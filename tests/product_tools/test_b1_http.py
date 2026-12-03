import json,socket,socketserver,threading,unittest
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from tempfile import TemporaryDirectory
from b1_host_driver import http

@unittest.skipUnless(hasattr(socket,'AF_UNIX'),'Linux host Unix transport')
class B1HTTP(unittest.TestCase):
    def test_real_unix_get_and_post(self):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*unused):pass
            def do_GET(self):self.reply({'ready':True})
            def do_POST(self):self.reply(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            def reply(self,value):
                raw=json.dumps(value).encode();self.send_response(200)
                self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
        with TemporaryDirectory() as temp:
            path=Path(temp)/'http.sock'
            with socketserver.UnixStreamServer(str(path),Handler) as server:
                thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
                try:
                    self.assertEqual(http(path,'GET','/health'),{'ready':True})
                    request={'prompt':'CPU TRANSPORT FIXTURE ONLY','max_tokens':4}
                    self.assertEqual(http(path,'POST','/v1/completions',request),request)
                finally:server.shutdown();thread.join(5)
