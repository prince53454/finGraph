import { useEffect, useMemo, useState } from "react";
import { Activity, ArrowDownRight, ArrowUpRight, Bell, CheckCircle2, ChevronDown, CircleHelp, Clock3, Database, FileJson2, Fingerprint, Gauge, Github, LayoutDashboard, Menu, Network, RefreshCw, Search, ShieldAlert, ShieldCheck, SlidersHorizontal, Sparkles, X } from "lucide-react";

const API_URL = (import.meta.env.VITE_API_URL || "https://fingraph-l1qv.onrender.com").replace(/\/$/, "");
type Health = { status?: string; models_loaded?: Record<string, boolean> };
type Prediction = { risk_score: number; predicted_class: number; model_version?: string };
const modelOptions = ["Random Forest", "Logistic Regression", "XGBoost"];

export default function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [healthLoading, setHealthLoading] = useState(true);
  const [healthError, setHealthError] = useState("");
  const [txId, setTxId] = useState("");
  const [featureText, setFeatureText] = useState("");
  const [model, setModel] = useState("Random Forest");
  const [busy, setBusy] = useState(false);
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [error, setError] = useState("");
  const [history, setHistory] = useState<Array<{id:string;score:number;label:string;time:string}>>([]);
  const [mobileNav, setMobileNav] = useState(false);

  async function checkHealth() {
    setHealthLoading(true); setHealthError("");
    try {
      const response = await fetch(`${API_URL}/api/health`);
      if (!response.ok) throw new Error(`API returned HTTP ${response.status}`);
      setHealth(await response.json());
    } catch (e) {
      setHealth(null); setHealthError(e instanceof Error ? e.message : "Unable to reach API");
    } finally { setHealthLoading(false); }
  }
  useEffect(() => { void checkHealth(); }, []);

  const loadedModels = useMemo(() => Object.entries(health?.models_loaded || {}).filter(([,v]) => v).map(([k]) => k), [health]);

  async function runPrediction(e: React.FormEvent) {
    e.preventDefault(); setError(""); setPrediction(null);
    const values = featureText.split(/[\s,]+/).filter(Boolean).map(Number);
    if (!txId.trim()) { setError("Enter a transaction ID."); return; }
    if (values.length !== 168 || values.some(v => !Number.isFinite(v))) {
      setError(`Expected exactly 168 finite numeric features. You entered ${values.length}.`); return;
    }
    setBusy(true);
    try {
      const response = await fetch(`${API_URL}/api/predict`, {
        method:"POST", headers:{"Content-Type":"application/json"},
        body:JSON.stringify({txId:txId.trim(), raw_features:values, model_name:model})
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || `Prediction failed (HTTP ${response.status})`);
      const result = data as Prediction; setPrediction(result);
      setHistory(old => [{id:txId.trim(),score:result.risk_score,label:result.predicted_class === 1 ? "Illicit risk" : "Licit prediction",time:new Date().toLocaleTimeString()}, ...old].slice(0,6));
    } catch (e) { setError(e instanceof Error ? e.message : "Prediction request failed"); }
    finally { setBusy(false); }
  }

  return <div className="app-shell">
    <aside className={`sidebar ${mobileNav ? "sidebar-open" : ""}`}>
      <div className="brand"><div className="brand-mark"><Network size={21}/></div><div><b>FinGraph<span>AI</span></b><small>RISK INTELLIGENCE</small></div><button className="mobile-close" onClick={()=>setMobileNav(false)}><X size={18}/></button></div>
      <div className="workspace-label">WORKSPACE</div>
      <nav>
        <a className="nav-item active"><LayoutDashboard size={17}/> Overview</a>
        <a className="nav-item" href="#analysis"><Activity size={17}/> Transaction analysis</a>
        <a className="nav-item" href="#history"><Clock3 size={17}/> Investigation history</a>
      </nav>
      <div className="sidebar-bottom">
        <div className="side-status"><span className={health && !healthError ? "pulse-dot" : "pulse-dot offline"}/><div><b>{health && !healthError ? "API connected" : "API unavailable"}</b><small>{health && !healthError ? "Backend responding" : "Connection needs attention"}</small></div></div>
        <div className="profile"><div className="avatar">FG</div><div><b>FinGraph workspace</b><small>Research environment</small></div><ChevronDown size={15}/></div>
      </div>
    </aside>

    <main className="main">
      <header className="topbar"><button className="mobile-menu" onClick={()=>setMobileNav(true)}><Menu/></button><div className="crumb">Workspace <span>/</span> <b>Overview</b></div><div className="top-actions"><span className="env-pill"><i/> RESEARCH MODE</span><button className="icon-btn" aria-label="Help"><CircleHelp size={18}/></button><button className="icon-btn" aria-label="Notifications"><Bell size={18}/></button><div className="top-avatar">FG</div></div></header>
      <div className="content">
        <section className="welcome-row"><div><div className="eyebrow"><Sparkles size={13}/> GRAPH-BASED FINANCIAL INTELLIGENCE</div><h1>Risk intelligence <em>overview</em></h1><p>Investigate transaction patterns, evaluate risk signals, and inspect model responses.</p></div><button className="refresh-btn" onClick={()=>void checkHealth()}><RefreshCw size={15}/> Refresh status</button></section>

        <section className="metric-grid">
          <div className="metric-card"><div className="metric-head"><span>API STATUS</span><Activity size={17}/></div><div className="metric-value">{healthLoading ? "Checking" : health && !healthError ? "Operational" : "Offline"}</div><div className="metric-foot"><span className={health && !healthError ? "green-text" : "red-text"}>{health && !healthError ? "● Connected to backend" : "● Backend connection issue"}</span></div></div>
          <div className="metric-card"><div className="metric-head"><span>MODELS AVAILABLE</span><Gauge size={17}/></div><div className="metric-value">{loadedModels.length}<small> / 3</small></div><div className="metric-foot">Reported by inference API</div></div>
          <div className="metric-card"><div className="metric-head"><span>ANALYSES THIS SESSION</span><Fingerprint size={17}/></div><div className="metric-value">{history.length.toString().padStart(2,"0")}</div><div className="metric-foot">Local session history</div></div>
          <div className="metric-card"><div className="metric-head"><span>DETECTION WORKFLOW</span><ShieldCheck size={17}/></div><div className="metric-value">168 <small>features</small></div><div className="metric-foot">Input vector · 90 selected by model pipeline</div></div>
        </section>

        <section className="status-banner"><div className="status-icon">{health && !healthError ? <CheckCircle2/> : <ShieldAlert/>}</div><div className="status-copy"><b>{health && !healthError ? "Backend service is responding" : healthLoading ? "Checking backend connection…" : "Backend connection unavailable"}</b><span>{healthError || (health ? "Health endpoint responded successfully. Model availability is shown below." : "The frontend is live. Check the backend service URL and deployment logs.")}</span></div><a href={`${API_URL}/docs`} target="_blank" rel="noreferrer">Open API docs <ArrowUpRight size={14}/></a></section>

        <div className="section-heading" id="analysis"><div><h2>Transaction analysis</h2><p>Submit a 168-value feature vector to the connected inference API.</p></div><span className="tag"><SlidersHorizontal size={13}/> MODEL INFERENCE</span></div>
        <div className="analysis-grid">
          <form className="panel analysis-form" onSubmit={runPrediction}>
            <div className="panel-title"><div className="panel-icon"><Search size={17}/></div><div><b>New investigation</b><small>Transaction-level risk assessment</small></div><span className="step">01 / INPUT</span></div>
            <label>TRANSACTION IDENTIFIER</label><input value={txId} onChange={e=>setTxId(e.target.value)} placeholder="e.g. 136276" />
            <div className="field-row"><label>INFERENCE MODEL</label><span className="field-note">Select available model</span></div>
            <select value={model} onChange={e=>setModel(e.target.value)}>{modelOptions.map(m=><option key={m}>{m}</option>)}</select>
            <div className="field-row"><label>FEATURE VECTOR · 168 VALUES</label><span className="field-note">{featureText.split(/[\s,]+/).filter(Boolean).length} / 168</span></div>
            <textarea value={featureText} onChange={e=>setFeatureText(e.target.value)} placeholder="Paste 168 comma- or space-separated numeric features…" rows={5}/>
            <div className="form-hint"><FileJson2 size={14}/> Use the same scaled feature representation expected by the backend.</div>
            {error && <div className="error-box">{error}</div>}
            <button className="primary-btn" disabled={busy || !health}>{busy ? <><RefreshCw className="spin" size={16}/> Analysing…</> : <><ShieldCheck size={16}/> Run risk assessment <ArrowUpRight size={15}/></>}</button>
            {!health && <div className="disabled-note">Prediction is enabled when the API is reachable.</div>}
          </form>

          <div className="panel result-panel">
            <div className="panel-title"><div className="panel-icon violet"><Gauge size={17}/></div><div><b>Inference result</b><small>Model output · current request</small></div><span className="step">02 / RESULT</span></div>
            {prediction ? <div className="result-content"><div className={`result-orb ${prediction.predicted_class === 1 ? "high" : "low"}`}><span>{(prediction.risk_score*100).toFixed(1)}<small>%</small></span><i>RISK SCORE</i></div><div className={`result-label ${prediction.predicted_class === 1 ? "danger" : "safe"}`}>{prediction.predicted_class === 1 ? "Elevated risk classification" : "Licit classification"}</div><p className="result-desc">This is the model's output for the submitted feature vector, not a verified determination of criminal activity.</p><div className="result-meta"><span>MODEL VERSION</span><b>{prediction.model_version || model}</b></div><div className="result-meta"><span>TRANSACTION</span><b>{txId}</b></div></div> : <div className="empty-result"><div className="empty-graphic"><Network size={35}/><span/><span/><span/></div><b>Awaiting transaction data</b><p>Submit a valid feature vector to view the model's risk score and predicted class.</p><div className="empty-foot"><ShieldAlert size={14}/> No prediction has been generated yet</div></div>}
          </div>
        </div>

        <div className="lower-grid">
          <section className="panel" id="history"><div className="panel-title"><div className="panel-icon"><Clock3 size={17}/></div><div><b>Recent investigations</b><small>Predictions from this browser session</small></div><span className="count">{history.length}</span></div>{history.length ? <div className="history-list">{history.map((item,i)=><div className="history-row" key={item.id+i}><div className="history-symbol"><Fingerprint size={16}/></div><div className="history-main"><b>{item.id}</b><small>{item.time} · {item.label}</small></div><div className="history-score">{(item.score*100).toFixed(1)}%</div><div className={item.score >= .5 ? "risk-dot high-dot" : "risk-dot"}/></div>)}</div> : <div className="empty-history">Your completed investigations will appear here.</div>}</section>
          <section className="panel"><div className="panel-title"><div className="panel-icon"><Database size={17}/></div><div><b>Model availability</b><small>Live response from backend health check</small></div></div><div className="model-list">{modelOptions.map((m,i)=>{const key=["logistic_regression","random_forest","xgboost"][i];const active=!!health?.models_loaded?.[key];return <div className="model-row" key={m}><div className="model-symbol">{i===0?"LR":i===1?"RF":"XG"}</div><div className="model-name"><b>{m}</b><small>{active?"Loaded in API process":"Not reported as loaded"}</small></div><span className={active?"model-state ready":"model-state"}>{active?"READY":"UNAVAILABLE"}</span></div>})}</div></section>
        </div>
        <footer><div><span className="footer-mark"><Network size={14}/></span> FinGraph AI <span className="footer-muted">· Research interface</span></div><div>Model outputs require independent validation before operational use.</div></footer>
      </div>
    </main>
  </div>;
}