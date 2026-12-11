"use strict";
const $ = id => document.getElementById(id);
const params = new URLSearchParams(location.search);
const historyPage = params.get("page") === "historique";
const validRun = id => /^\d{8}-\d{6}-[0-9a-f]{4}$/.test(id);
const steps = [
  ["upload", "Dépôt du CSV", "Enregistrement de la source dans Silo", "Enregistrement du dataset"],
  ["data", "Agent Data", "Analyse et prépare les données", "L’agent Data prépare les données"],
  ["training", "Agent Training", "Entraîne et compare les modèles", "L’agent Training entraîne les modèles"],
  ["qa", "Agent QA", "Évalue la performance et la robustesse", "L’agent QA évalue le meilleur modèle"],
  ["gate", "Contrôle qualité", "Vérifie les seuils avant approbation", "Vérification des critères de qualité"],
  ["approval", "Décision humaine", "Approuver ou refuser le modèle", "Enregistrement de la décision"],
  ["release", "Agent Release", "Enregistre le modèle approuvé dans le registre", "L’agent Release enregistre le modèle"]
];
const statusNames = {idle:"En attente",running:"En cours",done:"Terminé",review:"À valider",error:"Erreur",skip:"Non lancé",unknown:"Non vérifié"};
let dataset, columns = [], infoVersion = 0, job = null, watcher = null, watchVersion = 0, posting = false;
function el(tag, text, cls) {
  const e = document.createElement(tag);
  if (text != null) e.textContent = String(text);
  if (cls) e.className = cls;
  return e;
}
async function api(path, body, headers = {}, timeout=30000) {
  let response;
  try {
    response = await fetch(path, body == null ? {signal:AbortSignal.timeout(timeout)} : {
    method:"POST", body, headers:{"X-MLOps-Local":"1", ...headers}, signal:AbortSignal.timeout(timeout)
    });
  } catch(e) {
    if (e.name==="TimeoutError" || e.name==="AbortError") throw Error("Le serveur met trop de temps à répondre.");
    throw Error("Connexion à Studio momentanément indisponible.");
  }
  const result = await response.json().catch(()=>({message:"Réponse de Studio illisible."}));
  if (!response.ok) {
    const error=Error(result.message || "Le serveur ne répond pas.");
    error.status=response.status;
    throw error;
  }
  return result;
}
function duration(seconds) {
  if (seconds == null) return "—";
  if (seconds < 1) return "< 1 s";
  const s = Math.floor(seconds);
  return s < 60 ? s + " s" : Math.floor(s/60) + " min " + (s%60) + " s";
}
function set(id, value) { if ($(id).textContent !== value) $(id).textContent = value; }
function controls() {
  $("launch").disabled = !dataset || !$("target").value || !!job?.busy || posting;
  for (const id of ["approve", "reject", "resume"]) $(id).disabled = !!job?.busy || posting || monitorStale;
}
function sensitive() {
  const saved = new Set([...$("sensitive").querySelectorAll("input:checked")].map(box=>box.value));
  $("sensitive").replaceChildren(...columns.filter(c=>c!==$("target").value).map(c=>{
    const label = el("label");
    const box = el("input");
    box.type = "checkbox"; box.value = c; box.checked = saved.has(c);
    label.append(box, el("span", c)); return label;
  }));
}
async function preview(file) {
  const token = ++infoVersion;
  if (file && !historyPage && !job?.busy && !posting) {
    ++watchVersion;
    clearTimeout(watcher);
    refreshRun=null;
    runRequestInFlight=false;
    monitorStale=false;
    try { sessionStorage.removeItem("mlops.active"); } catch {}
    set("connection",""); set("decisionMessage","");
    render(null);
  }
  dataset = null; columns = [];
  $("config").hidden = true;
  $("sensitive").replaceChildren();
  $("target").replaceChildren(new Option("Sélectionner la cible", ""));
  controls();
  if (!file) return;
  set("fileName", file.name);
  set("fileInfo", (file.size/1024).toLocaleString("fr-FR",{maximumFractionDigits:1}) + " Kio");
  $("previewStatus").className = "message";
  if (!file.name.toLowerCase().endsWith(".csv") || file.size === 0 || file.size > 10*1024*1024) {
    set("previewStatus","Choisissez un CSV non vide de 10 Mio maximum."); return;
  }
  set("previewStatus","Lecture du CSV…");
  try {
    const info = await api("/api/preview", file, {"Content-Type":"application/octet-stream"}, 75000);
    if (token !== infoVersion) return;
    dataset = file; columns = info.columns;
    for (const c of columns) $("target").append(new Option(c,c));
    const table = el("table"), head = el("thead"), row = el("tr"), body = el("tbody");
    for (const c of columns.slice(0,8)) { const th = el("th", c); th.scope = "col"; row.append(th); }
    head.append(row); table.append(head, body);
    for (const line of info.preview) {
      const tr = el("tr");
      for (const v of line) tr.append(el("td",v ?? "—"));
      body.append(tr);
    }
    $("preview").replaceChildren(table);
    $("config").hidden = false;
    set("fileInfo", (Number.isInteger(info.rows) ? info.rows.toLocaleString("fr-FR")+" lignes · " : "Aperçu · ")+columns.length+" colonnes");
    set("previewStatus", (info.warnings || []).join(" "));
    sensitive();
  } catch (e) {
    if (token !== infoVersion) return;
    $("previewStatus").className="message error";
    set("previewStatus",e.message);
  }
  controls();
}
const stateFields = {data:"data",training:"training",qa:"qa",gate:"gate",release:"release"};
function codeFor(name, j) {
  if (!j) return "idle";
  const s = j.state || {};
  if (j.phases?.[name]) return j.phases[name].kind;
  if (name==="upload" && s.run_id) return "done";
  if (name==="approval") {
    const decision = (j.decision || s.approval)?.status;
    if (decision === "approved" || decision === "rejected") return "done";
    if (s.status === "WAITING_APPROVAL") return j.busy ? "running" : "review";
  }
  if (s.status==="FAILED" && s.current_step===name) return "error";
  if ((name === "data" && s.data?.target) || (name !== "data" && s[stateFields[name]])) return "done";
  if (name==="release" && (s.status==="REJECTED" || (s.status==="FAILED" && s.current_step!=="release"))) return "skip";
  if (name==="approval" && ["FAILED","REJECTED"].includes(s.status)) return "skip";
  if (s.status==="RUNNING" && !j.busy && !j.problem) return "unknown";
  return "idle";
}
const timeline = new Map(steps.map(([id,title,desc],index)=>{
  const row = el("li",null,"step"), num=el("span",String(index+1).padStart(2,"0"),"step-num");
  const copy=el("div"); copy.append(el("b",title),el("small",desc));
  const meta=el("div"), pill=el("div",null,"step-status"), time=el("span",null,"step-time");
  meta.append(pill,time); row.append(num,copy,meta); $("timeline").append(row);
  return [id,{row,num,pill,time}];
}));
let deployKey = null, deployTimer = null, deployPosting = false, deployGeneration = 0;
function showDeployment(d) {
  const notes = {
    ready:"Approuvé, pas encore déployé. Lancez le workflow pour publier cette version.",
    disabled:"Approuvé, pas encore déployé. Le workflow GitHub Actions n’est pas configuré dans Studio.",
    queued:"En file d’attente dans GitHub Actions."
  };
  set("deployStatus",d.message || notes[d.status] || "État du déploiement indisponible.");
  $("deployButton").disabled = deployPosting || d.status !== "ready";
  const link = $("deployLink");
  link.hidden = !d.url;
  if (d.url) link.href=d.url;
  clearTimeout(deployTimer);
  if (["queued", "running"].includes(d.status)) deployTimer=setTimeout(refreshDeployment, 10000);
}
async function refreshDeployment() {
  const key=deployKey, generation=++deployGeneration;
  if (!key || deployPosting) return;
  try {
    const d=await api("/api/runs/"+encodeURIComponent(key)+"/deployment");
    if (key===deployKey && generation===deployGeneration) showDeployment(d);
  } catch(e) {
    if (key!==deployKey || generation!==deployGeneration) return;
    if (e.status===404) {
      showDeployment({message:"Le serveur Studio doit être relancé pour activer le suivi du déploiement."});
      return;
    }
    showDeployment({message:e.message});
    deployTimer=setTimeout(refreshDeployment, 10000);
  }
}
function prepareDeployment(state) {
  const key = state.status==="SUCCEEDED" && state.approval?.status==="approved" &&
    state.gate?.decision==="promote" && state.release?.model_version ? state.run_id : null;
  $("deployPanel").hidden = !key;
  if (key===deployKey) return;
  deployKey=key;
  ++deployGeneration;
  clearTimeout(deployTimer);
  showDeployment({message:"Vérification de l’état du déploiement…"});
  if (key) refreshDeployment();
}
$("deployButton").addEventListener("click", async()=>{
  const key=deployKey;
  if (!key || deployPosting || monitorStale || $("deployButton").disabled) return;
  if (!window.confirm("Déployer le modèle approuvé du run "+key+" sur Kubernetes via GitHub Actions ?")) return;
  deployPosting=true;
  ++deployGeneration;
  showDeployment({message:"Demande de déploiement en cours…"});
  try {
    const d=await api("/api/runs/"+encodeURIComponent(key)+"/deployment",
      JSON.stringify({confirm:true}),{"Content-Type":"application/json"});
    if (key===deployKey) {
      deployPosting=false;
      showDeployment(d);
    }
  } catch(e) {
    if (key===deployKey) {
      showDeployment({message:e.message});
      deployTimer=setTimeout(refreshDeployment, 10000);
    }
  } finally {
    deployPosting=false;
  }
});
function render(j) {
  job=j; const s=j?.state || {};
  let badge="Prêt à démarrer", tone="idle", headline="En attente d’un dataset";
  let timing="Le tableau s’actualise automatiquement pendant tout le traitement.";
  const active = steps.find(([id])=>j?.phases?.[id]?.kind==="running");
  if (j?.problem || s.status==="FAILED") {
    badge="Interrompu"; tone="error"; headline="Le pipeline s’est arrêté";
    timing=j.problem || "Une étape a échoué. Consultez le journal et le terminal.";
  } else if (j?.busy) {
    badge="En cours"; tone="busy"; headline=active?.[3] || (j.run_id ? "L’orchestrateur prépare l’étape suivante" : "Le serveur initialise le pipeline");
    const elapsed=active && j.phases[active[0]].seconds;
    timing=active ? "Temps écoulé pour cette étape : "+duration(elapsed)+". "+(elapsed>=120 ? "Cette étape prend du temps. Vous pouvez laisser la page ouverte." : "La durée dépend des données et de la machine.") : (!j.run_id && (j.seconds ?? 0) >= 30 ? "Le premier lancement peut être plus lent. Le serveur charge encore les agents." : "En attente de la prochaine mise à jour.");
  } else if (s.status==="WAITING_APPROVAL") {
    tone="review"; badge=j.decision ? "Décision enregistrée" : "À valider";
    headline=j.decision ? "Une décision a déjà été enregistrée" : "Le modèle attend une décision humaine";
    timing=j.decision ? "Reprenez l’exécution pour appliquer la décision." : "Le calcul est terminé. Le pipeline ne reprend pas tout seul.";
  } else if (s.status==="SUCCEEDED") {
    tone="done"; badge="Terminé"; headline="Version enregistrée dans le registre";
    timing="Utilisez le bouton de déploiement pour mettre cette version en service.";
  } else if (s.status==="REJECTED") {
    tone="error"; badge="Modèle refusé"; headline="Le modèle ne sera pas publié";
    timing=s.approval?.status==="rejected" ? "Décision humaine : refus." : "Le modèle n’a pas passé le contrôle qualité.";
  } else if (s.status==="RUNNING") {
    badge="Dernier état connu"; headline="Aucune activité en direct disponible";
    timing="Ce run a été lancé ailleurs ou le serveur a redémarré. Les durées de ses étapes ne sont pas disponibles.";
  }
  $("runStatus").className="pill "+tone; set("runStatus",badge);
  $("activity").className="active-banner "+tone; set("headline",headline); set("timing",timing);
  set("runRef",j?.run_id ? j.filename+" · "+j.run_id : j?.filename || "Aucune exécution sélectionnée");
  set("total","Calcul : "+duration(j?.seconds));
  for (const [id, refs] of timeline) {
    const kind=codeFor(id,j);
    refs.row.className="step "+kind;
    if (kind==="running" || kind==="review") refs.row.setAttribute("aria-current","step");
    else refs.row.removeAttribute("aria-current");
    refs.pill.className="step-status "+kind; refs.pill.textContent=statusNames[kind];
    refs.time.textContent=j?.phases?.[id] ? duration(j.phases[id].seconds) : "";
  }
  $("results").hidden=!(s.decisions?.length || s.gate);
  const gate=s.gate;
  const model=s.training?.best_model_name || (typeof s.training?.best_model==="string" ? s.training.best_model : "");
  set("quality",(gate ? (gate.decision==="promote" ? "Contrôle qualité réussi." : "Contrôle qualité : modèle non promu.") : "Conclusions disponibles après l’évaluation.") +
      (model ? " Modèle : "+ model + "." : "") + (s.data?.target ? " Cible : "+s.data.target+"." : "") +
      (s.qa?.score != null ? " "+s.qa.metric+" : "+s.qa.score.toLocaleString("fr-FR",{maximumFractionDigits:4})+"." : "") +
      (s.release?.model_version ? " Version : "+s.release.model_version+"." : ""));
  $("gateReasons").replaceChildren(...(gate?.reasons || []).map(r=>el("li",r)));
  $("journal").replaceChildren(...(s.decisions || []).map(entry=>{
    const item=el("div"); item.append(el("b",entry.agent+" · "+entry.step),el("p",entry.decision),el("small",entry.rationale)); return item;
  }));
  $("decision").hidden=s.status!=="WAITING_APPROVAL" || !!j?.busy || !j?.run_id;
  for (const id of ["decisionFields","approve","reject"]) $(id).hidden=!!j?.decision;
  $("resume").hidden=!j?.decision;
  prepareDeployment(s);
  set("decisionHelp",j?.decision ? "Décision : "+(j.decision.status==="approved"?"approbation":"refus")+" · "+j.decision.by :
      "L’approbation enregistre la version. Le déploiement se lance séparément.");
  controls();
}
let refreshRun = null, runRequestInFlight = false, monitorStale = false;
function followDelay(run) {
  if (!run) return 0;
  if (run.busy) return 2000;
  if (run.state?.status === "WAITING_APPROVAL") return 5000;
  if (run.state?.status === "RUNNING") return 10000;
  return 0;
}
function rememberRun(key, run) {
  if (!key) return;
  try {
    if (!historyPage) {
      if (run?.busy) sessionStorage.setItem("mlops.active",key);
      else sessionStorage.removeItem("mlops.active");
    }
    if (validRun(key)) {
      const recent=JSON.parse(localStorage.getItem("mlops.history") || "[]");
      localStorage.setItem("mlops.history",JSON.stringify([key,...recent.filter(id=>id!==key)].slice(0,20)));
    }
  } catch { /* Browser storage is optional. */ }
}
function watch(key, initial) {
  const version=++watchVersion;
  clearTimeout(watcher);
  runRequestInFlight=false;
  monitorStale=!initial;
  if (initial) {
    set("connection","");
    render(initial);
    rememberRun(initial.run_id || key,initial);
  }
  let failures=0;
  function schedule(ms) {
    clearTimeout(watcher);
    if (ms) watcher=setTimeout(tick,ms);
  }
  async function tick() {
    if (version!==watchVersion || runRequestInFlight) return;
    runRequestInFlight=true;
    try {
      const next=await api("/api/runs/"+encodeURIComponent(key),null,{},10000);
      if (version!==watchVersion) return;
      const previous=job;
      key=next.run_id || key;
      rememberRun(key,next);
      monitorStale=false;
      failures=0;
      set("connection","");
      if (previous?.run_id===next.run_id && (next.decision || next.state?.status !== "WAITING_APPROVAL")) {
        set("decisionMessage","");
      }
      render(next);
      schedule(followDelay(next));
    } catch (e) {
      if (version!==watchVersion) return;
      monitorStale=true;
      controls();
      if (e.status===404 && !job && !/^\d{8}-\d{6}-[0-9a-f]{4}$/.test(key)) {
        set("connection","Exécution introuvable ou stockage indisponible. Réessayez avec son identifiant.");
        return;
      }
      const delay=Math.min(15000,2000*2**Math.min(failures++,3));
      set("connection","État non actualisé. Reconnexion automatique ; aucune décision n’est renvoyée.");
      schedule(delay);
    } finally {
      if (version===watchVersion) runRequestInFlight=false;
    }
  }
  refreshRun=()=>{if (!posting && !runRequestInFlight) { clearTimeout(watcher); void tick(); }};
  schedule(initial ? followDelay(initial) : 1);
}
window.addEventListener("online",()=>refreshRun?.());
document.addEventListener("visibilitychange",()=>{
  if (!document.hidden) refreshRun?.();
});
$("file").addEventListener("change",e=>preview(e.target.files[0]));
$("drop").addEventListener("dragover",e=>{e.preventDefault(); $("drop").classList.add("over");});
$("drop").addEventListener("dragleave",()=>$("drop").classList.remove("over"));
$("drop").addEventListener("drop",e=>{e.preventDefault(); $("drop").classList.remove("over"); preview(e.dataTransfer.files[0]);});
$("target").addEventListener("change",()=>{sensitive(); controls();});
$("launch").addEventListener("click",async()=>{
  if (posting || !dataset) return;
  const meta={filename:dataset.name, target:$("target").value,
    sensitive:[...$("sensitive").querySelectorAll("input:checked")].map(x=>x.value)};
  posting=true; controls(); set("previewStatus","Envoi du CSV…");
  try {
    const next=await api("/api/runs",dataset,{"Content-Type":"application/octet-stream",
        "X-Dataset":encodeURIComponent(JSON.stringify(meta))}, 90000);
    rememberRun(next.run_id || next.job_id,next);
    watch(next.job_id,next); set("previewStatus","");
    if (window.matchMedia("(max-width:740px)").matches) $("monitorTitle").scrollIntoView({block:"start"});
  } catch(e) { set("previewStatus",e.message+" Si le lancement est incertain, vérifiez dans Historique avant de recommencer."); }
  finally { posting=false; controls(); }
});
let lookupVersion=0;
async function reopen(key, quiet=false) {
  if (!validRun(key)) {
    if (!quiet) set("historyMessage","Saisissez un identifiant au format AAAAMMJJ-HHMMSS-xxxx.");
    return;
  }
  const version=++lookupVersion;
  set("historyMessage","Recherche de l’exécution…");
  try {
    const next=await api("/api/runs/"+encodeURIComponent(key),null,{},20000);
    if (version!==lookupVersion) return;
    set("historyMessage","");
    $("monitorPane").hidden=false;
    const url=new URL(location.href);
    url.searchParams.set("run",key);
    history.replaceState(null,"",url);

    set("connection",""); set("decisionMessage","");
    rememberRun(next.run_id || next.job_id || key,next);
    watch(next.job_id || key,next);
  } catch(e) {
    if (version===lookupVersion) set("historyMessage", e.message);
  }
}
async function listHistory() {
  let ids=[];
  try { ids=JSON.parse(localStorage.getItem("mlops.history") || "[]"); } catch {}
  try {
    const data=await api("/api/history",null,{},15000);
    ids=[...data.runs,...ids];
  } catch { /* Search by ID remains available even if the listing fails. */ }
  const list=$("historyList");
  const unique=[...new Set(ids.filter(validRun))].sort().reverse().slice(0,20);
  list.replaceChildren(...unique.map(id=>{
    const li=el("li"), a=el("a",id);
    a.href="/?page=historique&run="+encodeURIComponent(id);
    a.addEventListener("click",e=>{e.preventDefault(); $("runInput").value=id; void reopen(id);});
    li.append(a); return li;
  }));
  if (!list.children.length) list.append(el("li","Saisissez un identifiant pour retrouver une exécution.","muted"));
}
$("reopen").addEventListener("submit",e=>{e.preventDefault(); reopen($("runInput").value.trim());});
async function decide(action) {
  if (posting || monitorStale || !job?.run_id || job.busy || job.state?.status !== "WAITING_APPROVAL") return;
  const by=$("reviewer").value.trim(), comment=$("comment").value.trim();
  if (action!=="resume" && !by) { $("reviewer").focus(); set("decisionMessage","Indiquez qui prend la décision."); return; }
  if (action==="approved" && !window.confirm("Approuver et enregistrer ce modèle dans le registre ? Aucun déploiement Kubernetes ne sera lancé.")) return;
  const rid = job.run_id;
  posting=true; controls(); set("decisionMessage","");
  try {
    const next=await api("/api/runs/"+encodeURIComponent(rid)+"/decision",JSON.stringify({action,by,comment}),{"Content-Type":"application/json"});
    watch(next.job_id || rid,next);
  } catch(e) {
    // A response can be lost after the decision was already recorded.
    if (job?.run_id !== rid) return;
    set("decisionMessage",e.message);
    try {
      const latest=await api("/api/runs/"+encodeURIComponent(rid));
      if (job?.run_id !== rid) return;
      if (latest.busy || latest.decision || latest.state?.status !== "WAITING_APPROVAL") {
        set("decisionMessage","");
        watch(latest.job_id || rid,latest);
      }
    } catch { /* Keep the original error if the status cannot be refreshed. */ }
  }
  finally { posting=false; controls(); }
}
$("decision").addEventListener("submit",e=>{e.preventDefault(); if(e.submitter) decide(e.submitter.value);});
$("resume").addEventListener("click",()=>decide("resume"));
render(null);
$("navNew").setAttribute("aria-current",historyPage?"false":"page");
$("navHistory").setAttribute("aria-current",historyPage?"page":"false");
if (historyPage) {
  document.body.classList.add("history-view");
  document.title="Historique des exécutions · MLOps Studio";
  $("newHero").hidden=true;
  $("uploadPane").hidden=true;
  $("monitorPane").hidden=true;
  $("historyPage").hidden=false;
  void listHistory();
  const requested=params.get("run");
  if (requested) { $("runInput").value=requested; void reopen(requested); }
} else {
  let last;
  try { last=sessionStorage.getItem("mlops.active"); } catch {}
  if (last) watch(last,null);
}
