import fs from 'node:fs';
import https from 'node:https';
import path from 'node:path';
export function demoSession(ep, cert, port){
  let cached, pending;
  async function session(){
    if(cached && Date.now()<cached.until)return cached.data;
    if(!pending)pending=(async()=>{
      const cfg=JSON.parse(fs.readFileSync(path.join(ep.runtime,'secrets.json'),'utf8'));
      const u=cfg.users.find(u=>u.role==='clinicien');
      if(!u)throw Error('Compte de démonstration absent');
      const body=JSON.stringify({username:u.username,password:u.password});
      const result=await new Promise((resolve,reject)=>{
        const req=https.request(new URL('/v1/auth/login',ep.api),{method:'POST',ca:cert,headers:{'Content-Type':'application/json','Content-Length':Buffer.byteLength(body)},timeout:10000},res=>{
          let data='';res.setEncoding('utf8');res.on('data',c=>data+=c);res.on('error',reject);res.on('end',()=>{try{if(res.statusCode!==200)throw Error('Connexion API indisponible');const d=JSON.parse(data);if(d.role!=='clinicien'||typeof d.access_token!=='string')throw Error('Session invalide');resolve({access_token:d.access_token,role:d.role});}catch(e){reject(e)}});
        });req.on('error',reject);req.on('timeout',()=>req.destroy(Error('Timeout')));req.end(body);
      });cached={data:result,until:Date.now()+25*60*1000};return result;
    })().finally(()=>{pending=undefined});
    return pending;
  }
  const install=server=>{server.middlewares.use((req,res,next)=>{
    if(req.url?.split('?')[0]!=='/demo/session')return next();
    const host=`127.0.0.1:${port}`;
    const local=['127.0.0.1','::1','::ffff:127.0.0.1'].includes(req.socket.remoteAddress);
    const send=(status,data)=>{res.writeHead(status,{'Content-Type':'application/json','Cache-Control':'no-store','X-Content-Type-Options':'nosniff'});res.end(JSON.stringify(data))};
    if(!local||req.headers.host!==host||req.method!=='POST'||req.headers.origin!==`https://${host}`||req.headers['x-medireturn-demo']!=='1')return send(403,{detail:'Accès local uniquement.'});
    session().then(d=>send(200,d)).catch(()=>send(503,{detail:'Service de démonstration indisponible.'}));
  });};
  return {name:'medireturn-local-demo',configureServer:install,configurePreviewServer:install};
}
