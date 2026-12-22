import tempfile, threading, ssl, ipaddress
from pathlib import Path
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from cryptography import x509
from cryptography.hazmat.primitives import serialization
import requests
from gateway import certs, handler, allowed, private_ip
assert allowed('GET','/v1/patients?limit=200&offset=0')
assert not allowed('POST','/v1/patients')
assert not allowed('GET','/demo/session')
assert not allowed('GET','//example.com/health')
assert not allowed('GET','/v1/patients?limit=200&bad=0')
try:private_ip('8.8.8.8');raise AssertionError('public address accepted')
except ValueError:pass
with tempfile.TemporaryDirectory() as t:
    ca,leaf,key=certs(Path(t),ipaddress.IPv4Address('127.0.0.1'))
    pem=Path(t)/'root.pem';pem.write_bytes(x509.load_der_x509_certificate(ca.read_bytes()).public_bytes(serialization.Encoding.PEM))
    class Fake(BaseHTTPRequestHandler):
        def do_GET(self):
            status=200 if self.path=='/health' or self.headers.get('Authorization')=='Bearer test' else 401
            self.send_response(status);self.end_headers();self.wfile.write(b'{"ok":true}')
        def log_message(self,*a):pass
    def serve(cls):
        server=ThreadingHTTPServer(('127.0.0.1',0),cls);ctx=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER);ctx.load_cert_chain(leaf,key);server.socket=ctx.wrap_socket(server.socket,server_side=True);threading.Thread(target=server.serve_forever,daemon=True).start();return server,'https://127.0.0.1:'+str(server.server_port)
    b,url=serve(Fake);g,gw=serve(handler(url,str(pem)))
    try:
        assert requests.get(gw+'/health',verify=str(pem)).status_code==200
        assert requests.get(gw+'/v1/dashboard/advanced',verify=str(pem)).status_code==401
        assert requests.get(gw+'/v1/dashboard/advanced',headers={'Authorization':'Bearer test'},verify=str(pem)).status_code==200
        assert requests.post(gw+'/v1/patients',json={'label':'test'},verify=str(pem)).status_code==404
        print('PASS: TLS certificate verification, auth forwarding, unauthenticated rejection, write rejection, route filtering')
    finally:g.shutdown();b.shutdown();g.server_close();b.server_close()
