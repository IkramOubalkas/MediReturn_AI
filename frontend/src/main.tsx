import {AdvancedDashboard} from './dashboard';
import React,{useState,useEffect,useCallback,useRef,type FormEvent,type ReactNode} from 'react';
import {createRoot} from 'react-dom/client';
import type {Api,Dash,Output,Patient,Prediction,Role,Schema,SchemaResponse,Task,Values} from './types';
import {parseBatch,csvTemplate,queueOf,latestRisk} from './domain.mjs';
import './style.css';
import {FollowupAdvanced,AssistantAdvanced,AdvancedDetails} from './advanced';
const PAGES=['Accueil','Tableau de bord','Patients','Prédictions','Suivi des patients','Simulation','Assistant IA'] as const;
type Page=typeof PAGES[number];
const icons=['⌂','▤','♙','✧','♡','⇄','✦'];
const DISCLAIMER='Prototype académique — données historiques américaines, non validé cliniquement. Dossiers fictifs uniquement. Toute décision nécessite une revue humaine.';
const labels:Record<string,string>={age:'Tranche d’âge',admission_type_id:'Type d’admission',admission_source_id:'Origine de l’admission',discharge_disposition_id:'Destination à la sortie',time_in_hospital:'Durée du séjour (jours)',number_outpatient:'Visites ambulatoires antérieures',number_emergency:'Visites aux urgences antérieures',number_inpatient:'Hospitalisations antérieures',num_lab_procedures:'Nombre d’analyses de laboratoire',num_procedures:'Nombre de procédures',num_medications:'Nombre de médicaments',number_diagnoses:'Nombre de diagnostics',diag_1:'Diagnostic principal (code)',diag_2:'Deuxième diagnostic (code)',diag_3:'Troisième diagnostic (code)',max_glu_serum:'Résultat de glycémie',A1Cresult:'Résultat HbA1c',change:'Changement de traitement',diabetesMed:'Traitement du diabète',medical_specialty:'Spécialité médicale',payer_code:'Code de prise en charge',insulin:'Insuline',metformin:'Metformine',repaglinide:'Répaglinide',nateglinide:'Natéglinide',chlorpropamide:'Chlorpropamide',glimepiride:'Glimepiride',acetohexamide:'Acétohexamide',glipizide:'Glipizide',glyburide:'Glyburide',tolbutamide:'Tolbutamide',pioglitazone:'Pioglitazone',rosiglitazone:'Rosiglitazone',acarbose:'Acarbose',miglitol:'Miglitol',troglitazone:'Troglitazone',tolazamide:'Tolazamide'};
const valLabels:Record<string,string>={No:'Non',Yes:'Oui',Steady:'Stable',Up:'Augmentation',Down:'Diminution',Ch:'Modifié',Unknown:'Inconnu',None:'Non mesuré',Norm:'Normal'};
const medicalCodeLabels:Record<string,Record<string,string>>={"admission_type_id": {"1": "Urgence immédiate", "2": "Admission urgente", "3": "Admission programm\u00e9e", "4": "Nouveau-n\u00e9", "5": "Non disponible", "6": "Non renseign\u00e9", "7": "Centre de traumatologie", "8": "Non r\u00e9pertori\u00e9"}, "admission_source_id": {"1": "Orientation par un m\u00e9decin", "2": "Orientation par une clinique", "3": "Orientation par un organisme de soins (HMO)", "4": "Transfert depuis un h\u00f4pital", "5": "Transfert depuis un centre de soins infirmiers", "6": "Transfert depuis un autre \u00e9tablissement de sant\u00e9", "7": "Service des urgences", "8": "Orientation judiciaire ou polici\u00e8re", "9": "Non disponible", "10": "Transfert depuis un h\u00f4pital de proximit\u00e9 (CAH)", "11": "Naissance normale", "12": "Naissance pr\u00e9matur\u00e9e", "13": "Nouveau-n\u00e9 malade", "14": "Naissance hors \u00e9tablissement", "15": "Non disponible", "17": "Non renseign\u00e9", "18": "Transfert depuis un service de soins \u00e0 domicile", "19": "R\u00e9admission dans le m\u00eame service de soins \u00e0 domicile", "20": "Non r\u00e9pertori\u00e9", "21": "Inconnu ou invalide", "22": "Transfert hospitalier avec facturation distincte", "23": "Naissance dans cet h\u00f4pital", "24": "Naissance hors de cet h\u00f4pital", "25": "Transfert depuis un centre de chirurgie ambulatoire", "26": "Transfert depuis un service de soins palliatifs"}, "discharge_disposition_id": {"1": "Retour \u00e0 domicile", "2": "Transfert vers un autre h\u00f4pital de court s\u00e9jour", "3": "Transfert vers un centre de soins infirmiers", "4": "Transfert vers un centre de soins interm\u00e9diaires", "5": "Transfert vers un autre \u00e9tablissement hospitalier", "6": "Retour \u00e0 domicile avec soins", "7": "Sortie contre avis m\u00e9dical", "8": "Retour \u00e0 domicile avec traitement intraveineux", "9": "Hospitalisation dans le m\u00eame \u00e9tablissement", "10": "Transfert pour soins n\u00e9onatals", "11": "D\u00e9c\u00e8s", "12": "Patient toujours suivi ou retour ambulatoire pr\u00e9vu", "13": "Soins palliatifs \u00e0 domicile", "14": "Soins palliatifs en \u00e9tablissement", "15": "Transfert interne vers un lit de soins polyvalent", "16": "Soins ambulatoires dans un autre \u00e9tablissement", "17": "Soins ambulatoires dans le m\u00eame \u00e9tablissement", "18": "Non renseign\u00e9", "19": "D\u00e9c\u00e8s \u00e0 domicile", "20": "D\u00e9c\u00e8s en \u00e9tablissement", "21": "D\u00e9c\u00e8s, lieu inconnu", "22": "Transfert vers un centre de r\u00e9adaptation", "23": "Transfert vers un h\u00f4pital de long s\u00e9jour", "24": "Transfert vers un centre infirmier certifi\u00e9 Medicaid uniquement", "25": "Non r\u00e9pertori\u00e9", "26": "Inconnu ou invalide", "27": "Transfert vers un \u00e9tablissement de sant\u00e9 f\u00e9d\u00e9ral", "28": "Transfert vers un service psychiatrique", "29": "Transfert vers un h\u00f4pital de proximit\u00e9 (CAH)", "30": "Transfert vers un autre type d'\u00e9tablissement"}};
const fieldLabel=(f:string)=>labels[f]??f.replaceAll('-',' / ').replaceAll('_',' ');
const nameTask=(t:Task)=>t==='classification'?'Réadmission à 30 jours':'Durée du séjour';
const fmt=(n:number|undefined,d=1)=>typeof n==='number'&&Number.isFinite(n)?n.toLocaleString('fr-FR',{maximumFractionDigits:d,minimumFractionDigits:d}):'—';
const percent=(n:number|undefined)=>typeof n==='number'?`${fmt(n*100)} %`:'—';
const date=(s:string)=>new Date(s).toLocaleString('fr-FR',{dateStyle:'medium',timeStyle:'short'});
const errMsg=(e:unknown)=>e instanceof Error?e.message:'Une erreur est survenue.';
async function request<T>(path:string,token:string|null,options:RequestInit={}):Promise<T>{const res=await fetch(path,{...options,cache:'no-store',headers:{'Content-Type':'application/json',...(token?{Authorization:`Bearer ${token}`}:{})}});const body=await res.json().catch(()=>({}));if(!res.ok)throw Object.assign(new Error(typeof body.detail==='string'?body.detail:`Service indisponible (${res.status}).`),{status:res.status});return body as T;}
function useLoad<T>(api:Api,path:string){const [data,setData]=useState<T|null>(null),[error,setError]=useState(''),[busy,setBusy]=useState(true),[rev,setRev]=useState(0);useEffect(()=>{let alive=true;setBusy(true);setError('');setData(null);api<T>(path).then(v=>{if(alive)setData(v)}).catch(e=>{if(alive)setError(errMsg(e))}).finally(()=>{if(alive)setBusy(false)});return()=>{alive=false};},[api,path,rev]);return{data,error,busy,reload:()=>setRev(n=>n+1)};}
function Brand(){return <div className="brand"><div className="brand-mark"><svg viewBox="0 0 40 40" aria-hidden="true"><path d="M7 20h7l4-10 5 20 4-10h6" stroke="currentColor" strokeWidth="2.8" fill="none" strokeLinecap="round" strokeLinejoin="round"/><rect x="2" y="2" width="36" height="36" rx="12" stroke="currentColor" fill="none" opacity=".55"/></svg></div><div><b>MediReturn <span>AI</span></b><small>ESPACE HOSPITALIER</small></div></div>}
function Notice({children,kind='info'}:{children:ReactNode;kind?:'info'|'error'|'success'}){return <div className={'notice '+kind} role={kind==='error'?'alert':undefined}>{children}</div>}
function Header({tag,title,desc}:{tag:string;title:string;desc:string}){return <header className="page-head"><span className="eyebrow">{tag}</span><h1>{title}</h1><p>{desc}</p></header>}
function Panel({title,children,sub}:{title:string;children:ReactNode;sub?:string}){return <section className="panel"><div className="panel-head"><h2>{title}</h2>{sub&&<p>{sub}</p>}</div>{children}</section>}
function Load({busy,error}:{busy:boolean;error:string}){return <>{busy&&<p className="muted" role="status">Chargement…</p>}{error&&<Notice kind="error">{error}</Notice>}</>}
function Login({onLogin}:{onLogin:(t:string,r:Role,u:string)=>void}){const [username,setUser]=useState(''),[password,setPass]=useState(''),[error,setError]=useState(''),[busy,setBusy]=useState(false);async function submit(e:FormEvent){e.preventDefault();setError('');setBusy(true);try{const x=await request<{access_token:string;role:Role}>('/v1/auth/login',null,{method:'POST',body:JSON.stringify({username,password})});setPass('');onLogin(x.access_token,x.role,username);}catch(e){setError(errMsg(e))}finally{setBusy(false)}}return <div className="login-layout"><div className="login-hero"><Brand/><div><span className="hero-tag">AIDE À LA DÉCISION · PROTOTYPE</span><h1>Anticiper.<br/>Comprendre.<br/><em>Mieux accompagner.</em></h1><p>Un espace de travail dédié à l’estimation du séjour, à l’analyse du risque de réadmission et à la continuité du suivi.</p><div className="login-wave"><svg viewBox="0 0 500 100" aria-hidden="true"><path d="M0 50H140L160 30 180 75 205 12 230 91 255 50H500" fill="none" stroke="currentColor" strokeWidth="2"/></svg></div></div><small>Projet académique · Données fictives uniquement</small></div><div className="login-form"><form onSubmit={submit}><span className="eyebrow">CONNEXION SÉCURISÉE</span><h2>Bienvenue</h2><p className="muted">Connectez-vous à votre espace hospitalier.</p><label>Identifiant<input required autoComplete="username" value={username} onChange={e=>setUser(e.target.value)}/></label><label>Mot de passe<input required type="password" autoComplete="current-password" value={password} onChange={e=>setPass(e.target.value)}/></label>{error&&<Notice kind="error">{error}</Notice>}<button disabled={busy} className="primary full">{busy?'Connexion…':'Se connecter →'}</button><p className="fine">Session locale chiffrée · Accès selon votre rôle</p><Notice>{DISCLAIMER}</Notice></form></div></div>}

function Home({go}:{go:(p:Page)=>void}) {
    return (
        <div className="hospital-portal">

            <section className="portal-welcome">
                <div className="portal-intro">

                    <div className="portal-label">
                        MediReturn AI
                    </div>

                    <h1>Gestion des parcours hospitaliers</h1>

                    <p>
                        Consultez les dossiers patients,
                        estimez la durée des séjours
                        et organisez le suivi après la sortie
                        depuis un espace centralisé.
                    </p>

                    <div className="portal-actions">
                        <button
                            className="primary"
                            onClick={()=>go('Patients')}
                        >
                            Consulter les dossiers
                        </button>

                        <button
                            className="secondary"
                            onClick={()=>go('Tableau de bord')}
                        >
                            Tableau de bord
                        </button>
                    </div>

                </div>

                <div className="portal-photo"
                     aria-hidden="true">
                </div>
            </section>

            <section className="portal-services">

                <div className="portal-section-heading">
                    <h2>Services hospitaliers</h2>
                    <p>
                        Accédez aux outils de gestion et de suivi.
                    </p>
                </div>

                <div className="portal-grid">

                    <button
                        className="portal-module"
                        onClick={()=>go('Prédictions')}
                    >
                        <span className="portal-category">
                            Admission
                        </span>
                        <h3>Durée de séjour</h3>
                        <p>
                            Estimer la durée d'hospitalisation
                            à partir des informations disponibles
                            à l'admission.
                        </p>
                        <span className="portal-link">
                            Accéder aux estimations →
                        </span>
                    </button>

                    <button
                        className="portal-module"
                        onClick={()=>go('Prédictions')}
                    >
                        <span className="portal-category">
                            Sortie
                        </span>
                        <h3>Risque de réadmission</h3>
                        <p>
                            Évaluer le risque expérimental
                            de réadmission dans les 30 jours
                            suivant la sortie.
                        </p>
                        <span className="portal-link">
                            Évaluer le risque →
                        </span>
                    </button>

                    <button
                        className="portal-module"
                        onClick={()=>go('Suivi des patients')}
                    >
                        <span className="portal-category">
                            Après la sortie
                        </span>
                        <h3>Suivi des patients</h3>
                        <p>
                            Consulter les dossiers nécessitant
                            une revue humaine et organiser
                            les actions de suivi.
                        </p>
                        <span className="portal-link">
                            Consulter le suivi →
                        </span>
                    </button>

                </div>
            </section>

            <div className="portal-note">
                Outil expérimental d'aide à la décision.
                Les estimations nécessitent une revue humaine.
            </div>

        </div>
    );
}

function Dashboard({api,go}:{api:Api;go:(p:Page)=>void}){return <AdvancedDashboard api={api} go={go}/>}
function ResultCard({result,task}:{result:Output['resultat'];task:Task}){return <div className="result"><span className="eyebrow">{nameTask(task)}{task==='classification'?' · Score expérimental':''}</span>{task==='classification'?<><div className="result-main"><strong>{percent(result.probabilite)}</strong><span className={'pill '+(result.revue_humaine?'amber':'teal')}>{result.revue_humaine?'À examiner':'Sous le seuil expérimental'}</span></div></>:<><div className="result-main"><strong>{fmt(result.duree_estimee_jours)} <small>jours</small></strong></div><p>Intervalle indicatif : {result.intervalle_jours?.map(x=>fmt(x)).join(' – ')??'—'} jours. Non garanti pour un patient individuel.</p></>}{task!=='classification'&&<small>Estimation expérimentale, non clinique.</small>}</div>}
function Patients({api,role,onPredict}:{api:Api;role:Role;onPredict:(id:string)=>void}){const [offset,setOffset]=useState(0),q=useLoad<Patient[]>(api,`/v1/patients?limit=50&offset=${offset}`),[search,setSearch]=useState(''),[label,setLabel]=useState(''),[selected,setSelected]=useState<Patient|null>(null),[edit,setEdit]=useState(''),[error,setError]=useState(''),[busy,setBusy]=useState(false);const can=role!=='lecteur';async function open(id:string){setBusy(true);setError('');try{const p=await api<Patient>('/v1/patients/'+id);setSelected(p);setEdit(p.label)}catch(e){setError(errMsg(e))}finally{setBusy(false)}}async function create(e:FormEvent){e.preventDefault();setBusy(true);setError('');try{const p=await api<Patient>('/v1/patients',{method:'POST',body:JSON.stringify({label})});setLabel('');setOffset(0);q.reload();await open(p.id)}catch(e){setError(errMsg(e))}finally{setBusy(false)}}async function save(e:FormEvent){e.preventDefault();if(!selected)return;setBusy(true);try{await api('/v1/patients/'+selected.id,{method:'PATCH',body:JSON.stringify({label:edit})});q.reload();await open(selected.id)}catch(e){setError(errMsg(e))}finally{setBusy(false)}}return <><Header tag="GESTION DES DOSSIERS" title="Patients" desc="Créer et consulter les dossiers fictifs et leurs estimations historiques."/>{can&&<Panel title="Nouveau dossier fictif"><form className="inline-form" onSubmit={create}><label>Libellé fictif<input value={label} onChange={e=>setLabel(e.target.value)} required maxLength={100} placeholder="Ex. DÉMO – Patient 004"/></label><button className="primary" disabled={busy}>Créer le dossier</button></form></Panel>}<Load busy={q.busy||busy} error={error||q.error}/><div className="split"><Panel title="Dossiers" sub="Recherche dans la page affichée."><input aria-label="Rechercher un dossier" placeholder="Rechercher…" value={search} onChange={e=>setSearch(e.target.value)}/><div className="patient-list">{q.data?.filter(p=>p.label.toLocaleLowerCase().includes(search.toLocaleLowerCase())).map(p=><button key={p.id} className={'patient-row '+(p.id===selected?.id?'selected':'')} onClick={()=>open(p.id)}><span className="avatar">{p.label.slice(0,2).toUpperCase()}</span><span><b>{p.label}</b><small>{date(p.created_at)}</small></span><span className="chev">›</span></button>)}{q.data?.length===0&&<p className="muted">Aucun dossier sur cette page.</p>}</div><div className="between"><button className="secondary" disabled={offset===0} onClick={()=>setOffset(x=>x-50)}>Précédent</button><button className="secondary" disabled={(q.data?.length??0)<50} onClick={()=>setOffset(x=>x+50)}>Suivant</button></div></Panel><Panel title={selected?.label??'Détail du dossier'}>{selected?<>{can&&<form onSubmit={save} className="inline-form"><label>Libellé<input required maxLength={100} value={edit} onChange={e=>setEdit(e.target.value)}/></label><button className="secondary" disabled={busy}>Modifier</button></form>}<p className="fine">Créé le {date(selected.created_at)}</p>{can&&<button className="primary" onClick={()=>onPredict(selected.id)}>Nouvelle prédiction →</button>}<h3 className="section-title">Historique</h3>{selected.predictions?.map(p=><div key={p.id}><p className="fine">{date(p.created_at)}</p><ResultCard result={p.resultat} task={p.task}/></div>)}{!selected.predictions?.length&&<p className="muted">Aucune prédiction enregistrée.</p>}</>:<p className="muted">Sélectionnez un dossier dans la liste.</p>}</Panel></div></>}
function Fields({schema,values,setValues}:{schema:Schema;values:Values;setValues:(v:Values)=>void}){return <div className="fields">{Object.entries(schema).map(([f,s])=><label key={f}>{fieldLabel(f)}{s.type==='integer'?<input type="number" min={s.minimum} max={s.maximum} step="1" required={!s.nullable} value={values[f]??''} onChange={e=>setValues({...values,[f]:e.target.value===''?null:Number(e.target.value)})}/>:<select required={!s.nullable} value={String(values[f]??'')} onChange={e=>setValues({...values,[f]:e.target.value===''?null:e.target.value})}><option value="" disabled={!s.nullable}>{s.nullable?'Non renseigné':'Sélectionner'}</option>{s.values?.map(v=><option key={v} value={v}>{medicalCodeLabels[f]?.[String(v)]??valLabels[v]??v}</option>)}</select>}</label>)}</div>}
function downloadCSV(text:string){const url=URL.createObjectURL(new Blob(['\uFEFF'+text],{type:'text/csv;charset=utf-8'}));const a=document.createElement('a');a.href=url;a.download='modele_fictif_medireturn.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}
function ReadmissionFields({schema,values,setValues}:{schema:Schema;values:Values;setValues:(v:Values)=>void}) {
    const essential=['age','admission_type_id','admission_source_id','time_in_hospital','discharge_disposition_id','number_inpatient','number_outpatient','number_emergency','num_medications','number_diagnoses'];
    const primary=Object.fromEntries(essential.filter(k=>k in schema).map(k=>[k,schema[k]]));
    const extra=Object.fromEntries(Object.entries(schema).filter(([k])=>!essential.includes(k)));
    return <div className="readmission-fields">
        <Fields schema={primary} values={values} setValues={setValues}/>
        
        <details className="readmission-extra" onInvalidCapture={e=>{e.currentTarget.open=true}}>
            <summary>Informations médicales complémentaires</summary>
            <p className="fine">Valeurs d'exemple fictives, à adapter au scénario avant le calcul.</p>
            <Fields schema={extra} values={values} setValues={setValues}/>
        </details>
        <label className="readmission-confirm"><input type="checkbox" required/> <span>J'ai vérifié les informations et les valeurs d'exemple complémentaires.</span></label>
    </div>;
}

function Predictions({api,role,initial,simulation=false}:{api:Api;role:Role;initial?:string;simulation?:boolean}){const [task,setTask]=useState<Task>('regression'),[mode,setMode]=useState<'single'|'batch'>('single'),[schema,setSchema]=useState<SchemaResponse|null>(null),[values,setValues]=useState<Values>({}),[variant,setVariant]=useState<Values>({}),[patient,setPatient]=useState(initial??''),[patients,setPatients]=useState<Patient[]>([]),[result,setResult]=useState<Output[]>([]),[error,setError]=useState(''),[busy,setBusy]=useState(false),[file,setFile]=useState<File|null>(null);const admissionActive=!simulation&&mode==='single'&&task==='classification'&&!!schema?.champs.time_in_hospital;
const admissionKey=admissionActive?(patient||'none'):'';
const [admissionState,setAdmissionState]=useState({key:'',message:''});
const admissionPending=admissionActive&&admissionState.key!==admissionKey;
useEffect(()=>{
    if(!admissionActive||!schema){setAdmissionState({key:'',message:''});return;}
    let alive=true;
    const base:Values={...schema.exemple_fictif,time_in_hospital:null};
    setValues(base);setResult([]);setError('');setAdmissionState({key:'',message:''});
    if(!patient){setAdmissionState({key:admissionKey,message:'Aucun dossier associé. Valeurs fictives à vérifier.'});return;}
    api<{features:Values|null;created_at:string|null}>('/v1/patients/'+encodeURIComponent(patient)+'/admission-profile').then(r=>{
        if(!alive)return;
        const imported:Values={};
        for(const k of ['age','admission_type_id','admission_source_id','number_outpatient','number_emergency','number_inpatient']){
            const v=r.features?.[k],f=schema.champs[k];
            if(!f||v===undefined)continue;
            if((v===null&&f.nullable)||(f.type==='integer'&&typeof v==='number'&&Number.isInteger(v)&&v>=(f.minimum??0)&&v<=(f.maximum??Infinity))||(f.type==='string'&&typeof v==='string'&&f.values?.includes(v))) imported[k]=v;
        }
        setValues({...base,...imported});
        setAdmissionState({key:admissionKey,message:Object.keys(imported).length?`${Object.keys(imported).length} champs repris de la dernière estimation à l'admission. Vérifiez les valeurs ; les autres champs restent des exemples fictifs.`:'Aucune donnée d’admission réutilisable. Valeurs fictives à adapter.'});
    }).catch(()=>{if(alive)setAdmissionState({key:admissionKey,message:'Données d’admission indisponibles. Vérifiez et complétez le formulaire fictif manuellement.'})});
    return()=>{alive=false};
},[api,admissionActive,admissionKey,patient,schema]);
useEffect(()=>{let alive=true;setSchema(null);setValues({});setVariant({});setResult([]);setError('');api<SchemaResponse>('/v1/schema/'+task).then(v=>{if(alive){setSchema(v);setValues({...v.exemple_fictif});setVariant({...v.exemple_fictif})}}).catch(e=>{if(alive)setError(errMsg(e))});return()=>{alive=false}},[api,task]);useEffect(()=>{if(simulation)return;let alive=true;api<Patient[]>('/v1/patients?limit=200').then(v=>{if(alive)setPatients(v)}).catch(e=>{if(alive)setError(errMsg(e))});return()=>{alive=false}},[api,simulation]);async function submit(e:FormEvent){e.preventDefault();if(!schema||busy||admissionPending)return;if(admissionActive&&(typeof values.time_in_hospital!=='number'||!Number.isInteger(values.time_in_hospital)||values.time_in_hospital<1)){setError('Indiquez la dur\u00e9e observ\u00e9e du s\u00e9jour (au moins un jour).');return;}setBusy(true);setResult([]);setError('');try{if(simulation){const r=await api<Output[]>('/v1/predict/batch',{method:'POST',body:JSON.stringify({items:[{task,features:values},{task,features:variant}]})});setResult(r)}else if(mode==='batch'){if(!file)throw Error('Sélectionner un fichier CSV.');if(file.size>500000)throw Error('CSV trop volumineux.');const items=parseBatch(await file.text(),schema.champs,task);setResult(await api<Output[]>('/v1/predict/batch',{method:'POST',body:JSON.stringify({items})}))}else{setResult([await api<Output>('/v1/predict',{method:'POST',body:JSON.stringify({task,features:values,patient_id:patient||null})})])}}catch(e){setError(errMsg(e))}finally{setBusy(false)}}return <><Header tag={simulation?'EXPLORATION HYPOTHÉTIQUE':'ESTIMATIONS EXPÉRIMENTALES'} title={simulation?'Simulation':'Prédictions'} desc={simulation?'Comparer deux profils fictifs sans modifier les dossiers. Les différences ne démontrent pas un effet causal.':'Estimer la durée à l’admission ou le risque de réadmission à la sortie.'}/>{role==='lecteur'?<Notice>Votre rôle permet la consultation des dossiers, pas l’exécution de prédictions.</Notice>:<><div className="tabs">{(['regression','classification'] as Task[]).map(t=><button key={t} disabled={busy} className={task===t?'active':''} onClick={()=>{setTask(t);setFile(null)}}>{nameTask(t)}</button>)}</div>{error&&<Notice kind="error">{error}</Notice>}{schema?<form onSubmit={submit}><Panel title={simulation?'Profil initial fictif':mode==='batch'?'Import de profils fictifs':'Informations du profil fictif'} sub={task==='regression'?'Uniquement les informations disponibles à l’admission.':(admissionActive?undefined:'Informations disponibles à la sortie ; ne pas utiliser à l’admission.')}><fieldset disabled={busy||admissionPending}>{!simulation&&mode==='batch'?<><p>Utilisez le modèle CSV, en respectant les codes et les colonnes. 1 à 50 lignes. Les résultats ne sont pas associés à un dossier.</p><button type="button" className="secondary" onClick={()=>downloadCSV(csvTemplate(schema.exemple_fictif))}>Télécharger le modèle CSV</button><label>Fichier CSV<input type="file" accept=".csv,text/csv" required onChange={e=>setFile(e.target.files?.[0]??null)}/></label></>:<>{!admissionActive&&<Notice>Les champs sont préremplis avec un exemple fictif issu du schéma, et non un dossier réel.</Notice>}{!simulation&&<label>Dossier associé (facultatif)<select value={patient} onChange={e=>setPatient(e.target.value)}><option value="">Ne pas enregistrer</option>{patients.map(p=><option key={p.id} value={p.id}>{p.label}</option>)}{patient&&!patients.some(p=>p.id===patient)&&<option value={patient}>Dossier sélectionné précédemment</option>}</select></label>}{admissionActive?<><p className="admission-source" role="status">{admissionPending?"Chargement des informations d\u2019admission\u2026":admissionState.message}</p><ReadmissionFields key={admissionKey} schema={schema.champs} values={values} setValues={setValues}/></>:<Fields schema={schema.champs} values={values} setValues={setValues}/>}</>}</fieldset></Panel>{simulation&&<Panel title="Profil alternatif" sub="Modifier uniquement les champs que vous souhaitez comparer."><fieldset disabled={busy}><Fields schema={schema.champs} values={variant} setValues={setVariant}/><button type="button" className="secondary" onClick={()=>setVariant({...values})}>Copier le profil initial</button></fieldset></Panel>}<button className="primary" disabled={busy||admissionPending}>{busy?'Calcul en cours…':simulation?'Comparer les profils':'Calculer les estimations'}</button></form>:<p className="muted">Chargement du schéma…</p>}{result.length>0&&<Panel title={simulation?'Comparaison':'Résultats'}><div className={result.length>1?'result-grid':''}>{result.map((v,i)=><div key={i}>{result.length>1&&<p className="fine">{simulation?(i===0?'Profil initial':'Profil alternatif'):`Profil ${i+1}`}</p>}<ResultCard result={v.resultat} task={v.task}/>{v.prediction_id&&<small className="fine">Enregistré dans le dossier.</small>}</div>)}</div></Panel>}{schema&&simulation&&<AdvancedDetails api={api} task={task} values={values}/>}</>}</>}
function Followup({api,go}:{api:Api;go:(p:Page)=>void}){const [queue,setQueue]=useState<ReturnType<typeof queueOf>>([]),[busy,setBusy]=useState(false),[error,setError]=useState(''),[total,setTotal]=useState<number|null>(null);async function refresh(){setBusy(true);setError('');setQueue([]);setTotal(null);try{const pts=await api<Patient[]>('/v1/patients?limit=50');const histories:Patient[]=[];for(let i=0;i<pts.length;i+=5){histories.push(...await Promise.all(pts.slice(i,i+5).map(p=>api<Patient>('/v1/patients/'+p.id))))}setQueue(queueOf(histories));setTotal(histories.length)}catch(e){setError(errMsg(e))}finally{setBusy(false)}}return <><Header tag="CONTINUITÉ DES SOINS" title="Suivi des patients" desc="Prioriser les dossiers fictifs à partir de leur dernière estimation de réadmission."/><Notice>Liste de revue expérimentale, pas de triage médical. Les plans de suivi et tâches simulés seront ajoutés lors de l’intégration suivante.</Notice><Panel title="Liste de revue humaine" sub="Analyse des 50 dossiers les plus récents uniquement."><button className="primary" disabled={busy} onClick={refresh}>{busy?'Analyse…':'Actualiser la liste'}</button><Load busy={busy} error={error}/>{total!==null&&<p className="muted">{total} dossiers analysés · {queue.length} à revoir</p>}{queue.map(({patient,risk})=><div className="queue-row" key={patient.id}><span><b>{patient.label}</b><small>{date(risk.created_at)}</small></span><span className="pill amber">{percent(risk.resultat.probabilite)}</span></div>)}{total!==null&&queue.length===0&&<p>Aucun dossier à revoir dans cette liste.</p>}<button className="secondary" onClick={()=>go('Patients')}>Consulter les dossiers →</button></Panel></>}
function Assistant(){return <><Header tag="ASSISTANCE DOCUMENTAIRE" title="Assistant IA" desc="Un espace réservé à l’assistance sur les dossiers fictifs et le fonctionnement de l’application."/><Panel title="Intégration à venir"><div className="assistant-empty"><span>✦</span><h3>Assistant local en cours d’intégration</h3><p>La recherche documentaire, les citations et les réponses fondées sur les sources seront connectées en phase suivante. Aucun modèle de langage n’est appelé pour le moment.</p></div><Notice>L’assistant ne fournira ni diagnostic, ni prescription, ni décision médicale autonome.</Notice></Panel></>}
function App(){const [session,setSession]=useState<{token:string;role:Role;username:string}|null>(null),[page,setPage]=useState<Page>('Accueil'),[patient,setPatient]=useState(''),[mobile,setMobile]=useState(false);const [demoError,setDemoError]=useState(''),[attempt,setAttempt]=useState(0);useEffect(()=>{if(session)return;let active=true;setDemoError('');fetch('/demo/session',{method:'POST',headers:{'X-MediReturn-Demo':'1'},cache:'no-store'}).then(async r=>{if(!r.ok)throw Error('Service de démonstration indisponible.');return await r.json()}).then(d=>{if(active)setSession({token:d.access_token,role:d.role,username:'Démonstration'})}).catch(e=>{if(active)setDemoError(errMsg(e))});return()=>{active=false}},[session,attempt]);const token=session?.token??null;const api:Api=useCallback(async <T,>(p:string,o?:RequestInit)=>{try{return await request<T>(p,token,o)}catch(e){if((e as {status?:number}).status===401)setSession(null);throw e}},[token]);useEffect(()=>{if(!session)return;const timer=setTimeout(()=>setSession(null),30*60*1000);return()=>clearTimeout(timer)},[session]);function go(p:Page){setPage(p);setMobile(false);if(p!=='Prédictions')setPatient('');window.scrollTo(0,0)}if(!session)return <div className="login-layout"><div className="login-form"><Brand/><h2>{demoError?'Service indisponible':'Ouverture de MediReturn AI…'}</h2>{demoError&&<><Notice kind="error">{demoError}</Notice><button className="primary" onClick={()=>setAttempt(a=>a+1)}>Réessayer</button></>}</div></div>;return <div className="layout"><aside className={mobile?'sidebar opened':'sidebar'}><Brand/><div className="nav-label">NAVIGATION</div><nav>{PAGES.map((p,i)=>p==='Simulation'?null:<button aria-current={page===p?'page':undefined} className={page===p?'nav-active':''} key={p} onClick={()=>go(p)}><span className="nav-icon">{icons[i]}</span>{p}</button>)}</nav><div className="sidebar-bottom"><div className="local-dot"/> Prototype local<br/><small>Usage académique uniquement</small></div></aside><div className={page === 'Accueil' ? 'workspace home-background' : 'workspace'}><div className="topbar"><button className="mobile-toggle secondary" onClick={()=>setMobile(x=>!x)} aria-label="Menu">☰</button><span className="crumb">Espace hospitalier <span>/</span> {page}</span><div className="user-area"><span className="avatar">{session.username.slice(0,2).toUpperCase()}</span><span><b>{session.username}</b><small>{{admin:'Administrateur',clinicien:'Clinicien',lecteur:'Lecteur'}[session.role]}</small></span><span className="pill">Mode démonstration</span></div></div><main><Notice>{DISCLAIMER}</Notice>{page==='Accueil'&&<Home go={go}/>}{page==='Tableau de bord'&&<Dashboard api={api} go={go}/>}{page==='Patients'&&<Patients api={api} role={session.role} onPredict={id=>{setPatient(id);go('Prédictions')}}/>}{page==='Prédictions'&&<Predictions key="pred" api={api} role={session.role} initial={patient}/>}{page==='Suivi des patients'&&<FollowupAdvanced api={api}/>}{page==='Simulation'&&<Predictions key="sim" api={api} role={session.role} simulation/>}{page==='Assistant IA'&&<AssistantAdvanced api={api}/>}<footer>MediReturn AI · Prototype académique · Ne pas saisir de données personnelles réelles.</footer></main></div></div>}
createRoot(document.getElementById('root')!).render(<App/>);
