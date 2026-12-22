"""Authenticated LAN demonstration gateway. No credentials or patient data stored here."""
import argparse, ipaddress, json, os, re, ssl, sys
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, parse_qs
import requests
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID, ExtendedKeyUsageOID

NETWORKS=[ipaddress.ip_network(n) for n in ('192.168.0.0/16','10.0.0.0/8','172.16.0.0/12')]
def private_ip(value):
    ip=ipaddress.IPv4Address(value)
    if not any(ip in n for n in NETWORKS): raise ValueError('Private LAN IPv4 required')
    return ip

def certs(directory, ip):
    directory.mkdir(parents=True,exist_ok=True)
    ca=directory/'MediReturn-Mobile-CA.cer'; leaf=directory/'server.pem'; key=directory/'server-key.pem'
    try:
        existing=x509.load_pem_x509_certificate(leaf.read_bytes())
        assert ip in existing.extensions.get_extension_for_class(x509.SubjectAlternativeName).value.get_values_for_type(x509.IPAddress)
        assert existing.not_valid_after_utc > datetime.now(timezone.utc)+timedelta(days=1)
        assert ca.exists() and key.exists()
        return ca,leaf,key
    except (OSError,ValueError,AssertionError,x509.ExtensionNotFound): pass
    now=datetime.now(timezone.utc); end=now+timedelta(days=30)
    root_key=rsa.generate_private_key(public_exponent=65537,key_size=2048)
    server_key=rsa.generate_private_key(public_exponent=65537,key_size=2048)
    name=x509.Name([x509.NameAttribute(NameOID.COMMON_NAME,'MediReturn Mobile Demo CA')])
    root=(x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(root_key.public_key()).serial_number(x509.random_serial_number()).not_valid_before(now-timedelta(minutes=5)).not_valid_after(end).add_extension(x509.BasicConstraints(ca=True,path_length=0),True).add_extension(x509.KeyUsage(digital_signature=False,content_commitment=False,key_encipherment=False,data_encipherment=False,key_agreement=False,key_cert_sign=True,crl_sign=True,encipher_only=False,decipher_only=False),True).add_extension(x509.SubjectKeyIdentifier.from_public_key(root_key.public_key()),False).sign(root_key,hashes.SHA256()))
    server_name=x509.Name([x509.NameAttribute(NameOID.COMMON_NAME,str(ip))])
    cert=(x509.CertificateBuilder().subject_name(server_name).issuer_name(name).public_key(server_key.public_key()).serial_number(x509.random_serial_number()).not_valid_before(now-timedelta(minutes=5)).not_valid_after(end).add_extension(x509.BasicConstraints(ca=False,path_length=None),True).add_extension(x509.SubjectAlternativeName([x509.IPAddress(ip)]),False).add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]),False).add_extension(x509.KeyUsage(digital_signature=True,content_commitment=False,key_encipherment=True,data_encipherment=False,key_agreement=False,key_cert_sign=False,crl_sign=False,encipher_only=False,decipher_only=False),True).add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(root_key.public_key()),False).sign(root_key,hashes.SHA256()))
    ca.write_bytes(root.public_bytes(serialization.Encoding.DER)); leaf.write_bytes(cert.public_bytes(serialization.Encoding.PEM)); key.write_bytes(server_key.private_bytes(serialization.Encoding.PEM,serialization.PrivateFormat.PKCS8,serialization.NoEncryption()))
    # The CA private key is never written to disk.
    return ca,leaf,key

def allowed(method,path):
    u=urlsplit(path)
    if u.scheme or u.netloc or u.fragment:return False
    pid=r'[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}'
    if method=='POST':return not u.query and (u.path in {'/v1/auth/login','/v1/patients','/v1/predict','/v1/assistant'} or bool(re.fullmatch(r'/v1/followup/'+pid+r'/(create|approve)',u.path)))
    if method=='PATCH':return not u.query and bool(re.fullmatch(r'/v1/patients/'+pid+r'|/v1/followup/'+pid+r'/(outcome|tasks/(0|3|7|15|30))',u.path))
    if method!='GET':return False
    if u.path=='/v1/patients':
        q=parse_qs(u.query,keep_blank_values=True)
        return not(set(q)-{'limit','offset'}) and all(len(v)==1 and v[0].isdigit() for v in q.values())
    return not u.query and (u.path in {'/health','/v1/auth/me','/v1/dashboard/advanced','/v1/followup','/v1/schema/regression','/v1/schema/classification'} or bool(re.fullmatch(r'/v1/patients/[0-9a-fA-F-]{36}',u.path)))

def handler(backend, verify):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def reply(self,status,data,request_id=None):
            self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(data)));self.send_header('X-Content-Type-Options','nosniff')
            if request_id:self.send_header('X-Request-ID',request_id)
            self.end_headers();self.wfile.write(data)
        def error(self,status,message):self.reply(status,json.dumps({'detail':message}).encode())
        def forward(self):
            if not allowed(self.command,self.path):return self.error(404,'Route mobile indisponible.')
            if self.headers.get('Transfer-Encoding'):return self.error(400,'Requete invalide.')
            headers={'Accept':'application/json'}; data=None
            if self.path not in ('/health','/v1/auth/login'):
                auth=self.headers.get('Authorization','')
                if not auth.startswith('Bearer '):return self.error(401,'Authentification requise.')
                headers['Authorization']=auth
            if self.command in ('POST','PATCH'):
                try:n=int(self.headers.get('Content-Length','0'))
                except ValueError:return self.error(400,'Requete invalide.')
                if not 0<n<=32768:return self.error(413,'Requete trop volumineuse.')
                data=self.rfile.read(n);headers['Content-Type']='application/json'
            try:
                with requests.Session() as s:
                    s.trust_env=False
                    response=s.request(self.command,backend+self.path,headers=headers,data=data,verify=verify,timeout=(3,205 if self.path=='/v1/assistant' else 25),allow_redirects=False)
                if 300<=response.status_code<400:return self.error(502,'Reponse inattendue.')
                self.reply(response.status_code,response.content,response.headers.get('X-Request-ID'))
            except requests.RequestException:self.error(503,'API locale indisponible.')
        do_GET=forward;do_POST=forward;do_PATCH=forward;do_DELETE=forward;do_PUT=forward
    return Handler

def main():
    p=argparse.ArgumentParser();p.add_argument('--ip',required=True);p.add_argument('--prepare',action='store_true');a=p.parse_args();ip=private_ip(a.ip)
    root=Path(__file__).resolve().parents[2]; meta=json.loads((root/'artifacts/phase08_api/endpoints.json').read_text(encoding='utf-8-sig'))
    backend=meta['api'].rstrip('/');u=urlsplit(backend)
    if u.scheme!='https' or u.hostname!='127.0.0.1' or not u.port or u.path:raise RuntimeError('Expected loopback HTTPS API')
    verify=meta['certificate'];runtime=Path(os.environ['LOCALAPPDATA'])/'MediReturn_AI'/'mobile_tls'
    ca,leaf,key=certs(runtime,ip)
    cert=x509.load_der_x509_certificate(ca.read_bytes());print('PUBLIC CERTIFICATE:',ca,flush=True);print('SHA256:',cert.fingerprint(hashes.SHA256()).hex().upper(),flush=True)
    if a.prepare:return
    with requests.Session() as s:
        s.trust_env=False;s.get(backend+'/health',verify=verify,timeout=5).raise_for_status()
    ctx=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER);ctx.minimum_version=ssl.TLSVersion.TLSv1_2;ctx.load_cert_chain(str(leaf),str(key))
    server=ThreadingHTTPServer((str(ip),9443),handler(backend,verify));server.socket=ctx.wrap_socket(server.socket,server_side=True)
    print(f'MOBILE GATEWAY READY: https://{ip}:9443/health (Ctrl+C to stop)',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
if __name__=='__main__':main()
