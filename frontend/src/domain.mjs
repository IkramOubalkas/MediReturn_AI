export function csvRows(text) {
  const rows=[]; let row=[], val='', quote=false, after=false;
  for(let i=0;i<text.length;i++) {const c=text[i]; if(quote){if(c==='"'){if(text[i+1]==='"'){val+='"';i++;}else{quote=false;after=true;}}else val+=c;continue;}
    if(after && ![',','\r','\n'].includes(c))throw Error('CSV : caractère après guillemet.');
    if(c==='"'){if(val)throw Error('CSV : guillemet inattendu.');quote=true;continue;}
    if(c===','){row.push(val);val='';after=false;} else if(c==='\n'||c==='\r'){if(c==='\r'&&text[i+1]==='\n')i++;row.push(val);if(row.some(x=>x!==''))rows.push(row);row=[];val='';after=false;} else val+=c;
  } if(quote)throw Error('CSV : guillemet non fermé.');row.push(val);if(row.some(x=>x!==''))rows.push(row);return rows;
}
export function parseBatch(text,schema,task){const rows=csvRows(text.replace(/^\uFEFF/,'')); if(rows.length<2||rows.length>51)throw Error('Le CSV doit contenir de 1 à 50 lignes de données.');const head=rows.shift();const fields=Object.keys(schema);if(new Set(head).size!==head.length||head.length!==fields.length||fields.some(f=>!head.includes(f)))throw Error('Colonnes incorrectes : utiliser le modèle CSV.');return rows.map((r,i)=>{if(r.length!==head.length)throw Error(`Ligne ${i+2} : nombre de colonnes incorrect.`);const features={};head.forEach((f,j)=>{const s=schema[f],v=r[j];if(v===''&&s.nullable)features[f]=null;else if(s.type==='integer'){const n=Number(v);if(!/^\d+$/.test(v)||!Number.isSafeInteger(n)||n<s.minimum||n>s.maximum)throw Error(`Ligne ${i+2} : valeur numérique invalide (${f}).`);features[f]=n;}else{if(!s.values.includes(v))throw Error(`Ligne ${i+2} : catégorie invalide (${f}).`);features[f]=v;}});return {task,features};});}
export function csvTemplate(example){const quote=v=>'"'+String(v??'').replaceAll('"','""')+'"';return Object.keys(example).map(quote).join(',')+'\n'+Object.values(example).map(quote).join(',')+'\n';}
export function latestRisk(p){return p.predictions?.find(v=>v.task==='classification')??null;}
export function queueOf(patients){return patients.map(p=>({patient:p,risk:latestRisk(p)})).filter(x=>x.risk?.resultat.revue_humaine===true).sort((a,b)=>b.risk.resultat.probabilite-a.risk.resultat.probabilite);}
