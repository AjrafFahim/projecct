import React,{useState} from 'react';
import {createRoot} from 'react-dom/client';
import {Upload,Activity,Brain,FileText,BarChart3,AlertTriangle,CheckCircle,Menu,X,Clock,Download,Trash2,ArrowLeft} from 'lucide-react';
import './styles.css';

const API=import.meta.env.VITE_API_URL||'http://localhost:8000';
const disclaimer='Research prototype only. It is not a diagnostic device and must not guide treatment. A below-threshold score does not rule out disease. Seek qualified clinical evaluation.';
const isDicomFile=f=>/\.(dcm|dicom)$/i.test(f.name)||f.type==='application/dicom';
const findings=['Pneumothorax','Pleural Effusion','Cardiomegaly','Pneumonia'];

function Shell({page,setPage,children}){const[open,setOpen]=useState(false),links=['Home','Analyze','History','Evaluation','About'];return <><header><a className="brand" onClick={()=>setPage('Home')}><Brain/> PulmoAI <small>Research prototype</small></a><nav className={open?'open':''}>{links.map(x=><button key={x} className={(page==='Diagnosis'?'History':page)===x?'active':''} onClick={()=>{setPage(x);setOpen(false)}}>{x}</button>)}</nav><button className="icon mobile" onClick={()=>setOpen(!open)}>{open?<X/>:<Menu/>}</button></header><main>{children}</main><footer><strong>Research notice:</strong> {disclaimer}</footer></>}
function Home({go}){return <><section className="hero"><span className="eyebrow">ACADEMIC AI • RESEARCH MODEL</span><h1>Chest X-Ray<br/>Research Analysis</h1><p>Explore independent research scores from a chest X-ray model. Outputs are not a diagnosis and may be wrong.</p><div className="buttons"><button className="primary" onClick={()=>go('Analyze')}>Analyze X-Ray <Upload/></button><button onClick={()=>go('Evaluation')}>View evaluation <BarChart3/></button></div></section><section className="cards">{[['Independent scores','Each finding has its own score and threshold; findings can coexist.'],['Explainability','Grad-CAM shows influential image regions, not disease locations.'],['Research evaluation','Held-out metrics are shown with dataset and threshold context.']].map(([h,p])=><article key={h}><Activity/><h3>{h}</h3><p>{p}</p></article>)}</section></>}
function Analyze(){const[file,setFile]=useState(null),[result,setResult]=useState(null),[error,setError]=useState(''),[busy,setBusy]=useState(false),[patientInfo,setPatientInfo]=useState({name:'',patient_id:'',age:'',sex:''});const pick=e=>{const f=e.target.files?.[0];if(!f)return;if(f.size>100*1024*1024){setError('File is too large. Choose a file under 100 MB.');return}if(!['image/jpeg','image/png'].includes(f.type)&&!isDicomFile(f)){setError('Choose a JPG, PNG, or DICOM (.dcm) chest X-ray.');return}setFile(f);setResult(null);setError('')};const updatePatient=(field,value)=>setPatientInfo(current=>({...current,[field]:value}));async function run(){setBusy(true);setError('');try{const d=new FormData();d.append('file',file);d.append('patient_name',patientInfo.name);d.append('patient_id',patientInfo.patient_id);d.append('age',patientInfo.age);d.append('sex',patientInfo.sex);const r=await fetch(API+'/api/predict',{method:'POST',body:d});if(!r.ok)throw new Error((await r.json()).detail||'Analysis failed');setResult(await r.json())}catch(e){setError(e.message)}finally{setBusy(false)}}return <section className="diagnose"><span className="eyebrow">CHEST X-RAY RESEARCH MODEL</span><h1>Analyze a Chest X-Ray</h1><p className="sub">JPG, PNG, or single-frame CR/DX DICOM (.dcm). Each prediction, image, and PDF is saved to the server’s 20-record history.</p><div className="patient-fields"><label>Name (optional)<input value={patientInfo.name} onChange={e=>updatePatient('name',e.target.value)}/></label><label>Patient / case ID (optional)<input value={patientInfo.patient_id} onChange={e=>updatePatient('patient_id',e.target.value)}/></label><label>Age (optional)<input type="number" min="0" max="120" value={patientInfo.age} onChange={e=>updatePatient('age',e.target.value)}/></label><label>Sex (optional)<select value={patientInfo.sex} onChange={e=>updatePatient('sex',e.target.value)}><option value="">Not provided</option><option>Female</option><option>Male</option><option>Other</option><option>Prefer not to say</option></select></label></div><label className="drop"><Upload size={34}/><strong>{file?file.name:'Drop an image here or browse files'}</strong><small>Maximum 100 MB • JPG / PNG / DICOM (.dcm)</small><input type="file" accept="image/jpeg,image/png,application/dicom,.dcm,.dicom" onChange={pick}/></label>{file&&(isDicomFile(file)?<p className="sub">DICOM selected. Converted preview appears after analysis.</p>:<img className="preview" src={URL.createObjectURL(file)} alt="Uploaded X-ray"/>)}<button disabled={!file||busy} className="primary analyze" onClick={run}>{busy?'Analyzing…':'Analyze X-Ray'} <Activity/></button>{error&&<div className="alert"><AlertTriangle/> {error}</div>}{result&&<Results data={result} file={file} patientInfo={patientInfo}/>}</section>}
function Results({data,file,patientInfo}){const[view,setView]=useState('gradcam_image'),[reportBusy,setReportBusy]=useState(false),[reportError,setReportError]=useState('');async function downloadReport(){setReportBusy(true);setReportError('');try{if(data.history_saved&&data.history_id){window.location.href=API+'/history/'+data.history_id+'/report';return}const form=new FormData();form.append('file',file);form.append('patient_name',patientInfo.name);form.append('patient_id',patientInfo.patient_id);form.append('age',patientInfo.age);form.append('sex',patientInfo.sex);const response=await fetch(API+'/download-report',{method:'POST',body:form});if(!response.ok){const body=await response.json().catch(()=>({}));throw new Error(body.detail||'Could not generate the PDF report.')}const url=URL.createObjectURL(await response.blob()),link=document.createElement('a');link.href=url;link.download='pulmoai-report.pdf';link.click();window.setTimeout(()=>URL.revokeObjectURL(url),1000)}catch(e){setReportError(e.message)}finally{setReportBusy(false)}}const fallbackImage=isDicomFile(file)?(data.history_saved?API+'/history/'+data.history_id+'/original':null):URL.createObjectURL(file);const selectedImage=view==='original'?fallbackImage:(data[view]||fallbackImage);return <section className="result"><div className="result-top"><div><span className="eyebrow">MODEL OUTPUT — NOT A DIAGNOSIS</span><h2>Research finding scores</h2><p>Threshold flags are research operating points, not clinical diagnoses.</p>{data.history_error&&<div className="alert"><AlertTriangle/> {data.history_error}</div>}<button className="primary" onClick={downloadReport} disabled={reportBusy}>{reportBusy?'Generating report…':'Download PDF Report'} <Download/></button>{reportError&&<div className="alert"><AlertTriangle/> {reportError}</div>}</div><div className="confidence"><small>MODEL VERSION</small><strong>{data.model_version}</strong></div></div><div className="findings">{findings.map(name=>{const score=data.finding_scores[name],threshold=data.thresholds[name];return <article className="finding" key={name}><div className="finding-title"><strong>{name}</strong><span>{(score*100).toFixed(1)}% score</span></div><div className="probbar"><i style={{width:(score*100)+'%'}}/></div><small>Research threshold: {(threshold*100).toFixed(0)}% · {data.threshold_flags[name]?'at or above threshold':'below threshold'} (does not rule out disease)</small></article>})}</div><div className="images"><div><h3>Model attention visualization</h3><div className="tabs">{['original','heatmap_image','gradcam_image'].map(x=><button key={x} className={view===x?'active':''} onClick={()=>setView(x)}>{x==='original'?'Original':x==='heatmap_image'?'Heatmap':'Overlay'}</button>)}</div>{selectedImage?<img src={selectedImage} alt="X-ray visualization"/>:<p className="empty-image">Converted DICOM image is unavailable because the history record could not be saved.</p>}<p>Grad-CAM highlights model-influential regions. It is not a lesion map and does not establish a diagnosis.</p></div><aside><h3>Technical checks</h3>{data.image_quality.warnings.length?data.image_quality.warnings.map(x=><p className="warn" key={x}><AlertTriangle/> {x}</p>):<p className="ok"><CheckCircle/> No technical quality warnings.</p>}<small>{data.image_quality.technical_notice}</small><hr/><p><Clock/> {data.inference_time} sec inference</p><p>Grad-CAM target: {data.gradcam_target}</p><button onClick={()=>window.open(API+'/docs','_blank')}><FileText/> API details</button></aside></div></section>}
async function historyRequest(path,options){const response=await fetch(API+path,options);const body=await response.json().catch(()=>({}));if(!response.ok)throw new Error(body.detail||'History request failed.');return body}
function HistoryPage({onView}) {
  const [items, setItems] = useState([]);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);
  const [patientQuery, setPatientQuery] = useState('');

  async function refresh() {
    setError('');
    try {
      setItems(await historyRequest('/history'));
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }

  React.useEffect(() => { refresh(); }, []);

  async function remove(id) {
    if (!window.confirm('Delete this history record and its stored files?')) return;
    try {
      await historyRequest('/history/' + id, {method: 'DELETE'});
      await refresh();
    } catch (e) {
      setError(e.message);
    }
  }

  async function clearAll() {
    if (!window.confirm('Clear all history and permanently delete every stored image and PDF?')) return;
    try {
      await historyRequest('/history', {method: 'DELETE'});
      await refresh();
    } catch (e) {
      setError(e.message);
    }
  }

  const query = patientQuery.trim().toLowerCase();
  const filteredItems = items.filter(item =>
    String(item.patient_id || '').toLowerCase().includes(query)
  );

  return <section className="history-page">
    <div className="history-header">
      <div>
        <span className="eyebrow">SAVED PREDICTIONS</span>
        <h1>Patient History</h1>
        <p className="sub">The most recent 20 records are kept on this server.</p>
      </div>
      <button className="danger-button" disabled={!items.length} onClick={clearAll}>
        <Trash2/> Clear All History
      </button>
    </div>
    {items.length > 0 && <div className="history-search">
      <label htmlFor="history-patient-search">Find by patient ID</label>
      <input
        id="history-patient-search"
        type="search"
        value={patientQuery}
        onChange={e => setPatientQuery(e.target.value)}
        placeholder="Enter patient ID"
        autoComplete="off"
      />
    </div>}
    {error && <div className="alert"><AlertTriangle/> {error}</div>}
    {loading ? <p>Loading history…</p> :
      items.length === 0 ? <div className="empty-history">
        <FileText/><h2>No history yet</h2><p>Predictions you run will appear here.</p>
      </div> :
      filteredItems.length === 0 ? <div className="empty-history history-no-results">
        <FileText/><h2>No matching patient ID</h2><p>Try a different ID.</p>
      </div> :
      <div className="eval-table">
        <table>
          <thead><tr>
            <th>Date</th><th>Patient / case</th><th>Highest-scoring finding</th><th>Score</th><th>Actions</th>
          </tr></thead>
          <tbody>{filteredItems.map(item => <tr key={item.id}>
            <td>{new Date(item.created_at).toLocaleString()}</td>
            <td>{item.patient_name || item.patient_id || 'Not provided'}
              {item.patient_name && item.patient_id && <small className="history-subid">{item.patient_id}</small>}
            </td>
            <td>{item.predicted_class}</td>
            <td>{(item.confidence * 100).toFixed(1)}%</td>
            <td><div className="history-actions">
              <button onClick={() => onView(item.id)}>View Diagnosis</button>
              <button onClick={() => { window.location.href = API + '/history/' + item.id + '/report'; }}>
                <Download/> PDF
              </button>
              <button className="danger-button" onClick={() => remove(item.id)}>
                <Trash2/> Delete
              </button>
            </div></td>
          </tr>)}</tbody>
        </table>
      </div>
    }
  </section>;
}
function HistoryDiagnosis({recordId,onBack}){const[data,setData]=useState(null),[error,setError]=useState(''),[loading,setLoading]=useState(true);React.useEffect(()=>{let active=true;historyRequest('/history/'+recordId).then(value=>{if(active)setData(value)}).catch(e=>{if(active)setError(e.message)}).finally(()=>{if(active)setLoading(false)});return()=>{active=false}},[recordId]);if(loading)return <section><p>Loading diagnosis…</p></section>;if(error)return <section><div className="alert"><AlertTriangle/> {error}</div><button onClick={onBack}><ArrowLeft/> Back to History</button></section>;const scores=Object.entries(data.all_probabilities||{}).sort((a,b)=>b[1]-a[1]);return <section className="result history-diagnosis"><button onClick={onBack}><ArrowLeft/> Back to History</button><div className="result-top history-detail-top"><div><span className="eyebrow">SAVED MODEL OUTPUT</span><h2>{data.predicted_class}</h2><p>{new Date(data.created_at).toLocaleString()} · {(data.confidence*100).toFixed(1)}% model score</p><p>{data.patient_name||'Name not provided'}{data.patient_id?` · Case ID: ${data.patient_id}`:''}{data.age!==null?` · Age ${data.age}`:''}{data.sex?` · ${data.sex}`:''}</p><button className="primary" onClick={()=>{window.location.href=API+data.report_url}}><Download/> Download PDF Report</button></div><div className="confidence"><small>REPORT ID</small><strong>{data.report_id}</strong></div></div><div className="images history-images"><div><h3>Original X-ray</h3>{data.original_image_available?<img src={API+data.original_image_url} alt="Original chest X-ray"/>:<p className="empty-image">Original image is no longer available.</p>}</div><div><h3>Grad-CAM overlay</h3>{data.gradcam_available?<img src={API+data.gradcam_url} alt="Grad-CAM overlay"/>:<p className="empty-image">Grad-CAM was unavailable for this prediction.</p>}</div></div><h3>Finding scores</h3><div className="findings">{scores.map(([name,score])=><article className="finding" key={name}><div className="finding-title"><strong>{name}</strong><span>{(score*100).toFixed(1)}% score</span></div><div className="probbar"><i style={{width:(score*100)+'%'}}/></div></article>)}</div><h3>Score chart</h3><div className="history-chart">{scores.map(([name,score])=><div className="history-chart-row" key={name}><span>{name}</span><div className="probbar"><i style={{width:(score*100)+'%'}}/></div><strong>{(score*100).toFixed(1)}%</strong></div>)}</div></section>}
function Evaluation(){const[info,setInfo]=useState(null),[error,setError]=useState('');React.useEffect(()=>{fetch(API+'/api/model-info').then(r=>r.json()).then(setInfo).catch(e=>setError(e.message))},[]);const per=info?.evaluation?.per_finding;return <section><span className="eyebrow">HELD-OUT NIH TEST SET</span><h1>Evaluation Summary</h1><p className="sub">Metrics are from this research run, not independent clinical validation. Thresholds were selected on validation data.</p>{error&&<p>{error}</p>}{!per&&<p>Evaluation metrics unavailable until backend is connected.</p>}{per&&<div className="eval-table"><table><thead><tr><th>Finding</th><th>AUROC</th><th>AUPRC</th><th>Sensitivity</th><th>Specificity</th><th>Threshold</th></tr></thead><tbody>{findings.map(n=>{const m=per[n];return <tr key={n}><td>{n}</td><td>{(m.auroc*100).toFixed(1)}%</td><td>{(m.auprc*100).toFixed(1)}%</td><td>{(m.sensitivity*100).toFixed(1)}%</td><td>{(m.specificity*100).toFixed(1)}%</td><td>{m.threshold.toFixed(2)}</td></tr>})}</tbody></table></div>}</section>}
function About(){return <section className="about"><span className="eyebrow">ABOUT PULMOAI</span><h1>Research in context</h1><h3>What this model does</h3><p>Produces research scores using a chest X-ray model trained with NIH ChestX-ray14 report-derived labels.</p><h3>What it does not do</h3><p>It has no normal class. The model cannot confirm or rule out disease, and its output should not be used for clinical decisions. NIH labels are noisy research labels and this evaluation is not clinical validation.</p></section>}
function App(){const[page,setPage]=useState('Home'),[historyId,setHistoryId]=useState(null);const body=page==='Home'?<Home go={setPage}/>:page==='Analyze'?<Analyze/>:page==='History'?<HistoryPage onView={id=>{setHistoryId(id);setPage('Diagnosis')}}/>:page==='Diagnosis'?<HistoryDiagnosis recordId={historyId} onBack={()=>setPage('History')}/>:page==='Evaluation'?<Evaluation/>:<About/>;return <Shell page={page} setPage={setPage}>{body}</Shell>}
createRoot(document.getElementById('root')).render(<App/>);
