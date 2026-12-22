import tempfile, threading, ssl, ipaddress, json
from pathlib import Path
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from cryptography import x509
from cryptography.hazmat.primitives import serialization
import requests
from gateway import certs, handler, allowed
pid='12345678-1234-1234-1234-123456789abc'
for method,path in [('GET','/v1/schema/regression'),('GET','/v1/schema/classification'),('POST','/v1/patients'),('PATCH','/v1/patients/'+pid),('POST','/v1/predict'),('POST','/v1/assistant'),('POST',f'/v1/followup/{pid}/create'),('POST',f'/v1/followup/{pid}/approve'),('PATCH',f'/v1/followup/{pid}/tasks/7'),('PATCH',f'/v1/followup/{pid}/outcome')]: assert allowed(method,path),(method,path)
for method,path in [('DELETE','/v1/patients/'+pid),('POST','/v1/predict/batch'),('GET','/demo/session'),('GET','/docs'),('GET','/openapi.json'),('PATCH',f'/v1/followup/{pid}/tasks/8'),('POST','/v1/predict?x=1'),('GET','//example.com/health'),('PATCH','/v1/auth/me')]: assert not allowed(method,path),(method,path)
with tempfile.TemporaryDirectory() as td:
    ca,leaf,key=certs(Path(td),ipaddress.IPv4Address('127.0.0.1'))
    pem=Path(td)/'root.pem';pem.write_bytes(x509.load_der_x509_certificate(ca.read_bytes()).public_bytes(serialization.Encoding.PEM))
    seen=[]
    class Fake(BaseHTTPRequestHandler):
        def handle_request(self):
            auth=self.headers.get('Authorization'); body=self.rfile.read(int(self.headers.get('Content-Length','0')))
            seen.append((self.command,self.path,auth,body))
            if self.path=='/health':status=200
            elif auth not in ('Bearer clinician','Bearer reader'):status=401
            elif self.command in ('POST','PATCH') and self.path!='/v1/assistant' and auth=='Bearer reader':status=403
            else:status=200
            self.send_response(status);self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(b'{"ok":true}')
        do_GET=do_POST=do_PATCH=handle_request
        def log_message(self,*args):pass
    def serve(cls):
        server=ThreadingHTTPServer(('127.0.0.1',0),cls);ctx=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER);ctx.load_cert_chain(leaf,key);server.socket=ctx.wrap_socket(server.socket,server_side=True);threading.Thread(target=server.serve_forever,daemon=True).start();return server,'https://127.0.0.1:'+str(server.server_port)
    backend,url=serve(Fake);gateway,gw=serve(handler(url,str(pem)))
    try:
        def req(method,path,token=None,body=None):return requests.request(method,gw+path,headers={'Authorization':'Bearer '+token} if token else {},json=body,verify=str(pem),timeout=5)
        assert req('GET','/health').status_code==200
        assert req('POST','/v1/patients',body={'label':'test'}).status_code==401
        assert req('POST','/v1/patients','reader',{'label':'test'}).status_code==403
        assert req('POST','/v1/patients','clinician',{'label':'test'}).status_code==200
        assert json.loads(seen[-1][3])=={'label':'test'}
        assert req('PATCH',f'/v1/followup/{pid}/tasks/7','clinician',{'done':True}).status_code==200
        assert seen[-1][0]=='PATCH' and json.loads(seen[-1][3])=={'done':True}
        assert req('POST','/v1/assistant','reader',{'question':'test','history':[]}).status_code==200
        assert req('DELETE','/v1/patients/'+pid,'clinician').status_code==404
        assert req('POST','/v1/predict','clinician',{'x':'a'*33000}).status_code==413
    finally:
        gateway.shutdown();backend.shutdown();gateway.server_close();backend.server_close()
print('PASS: allowed routes, forbidden routes, verified TLS, bearer forwarding, simulated role enforcement, PATCH forwarding, request size limit')
