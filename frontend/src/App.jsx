import React, { useState, useEffect } from 'react'
import axios from 'axios'
import { FileText, BarChart3, Search, Upload, RefreshCw, Layers } from 'lucide-react'
import './App.css'

function App() {
  const [view, setView] = useState('dashboard')
  const [models, setModels] = useState({ ollama: [], huggingface: [] })
  const [metrics, setMetrics] = useState([])
  const [uploadFiles, setUploadFiles] = useState([])
  const [selectedModelType, setSelectedModelType] = useState('ollama')
  const [selectedModelName, setSelectedModelName] = useState('')
  const [uploadResults, setUploadResults] = useState([])
  const [isProcessing, setIsProcessing] = useState(false)
  const [searchQuery, setSearchQuery] = useState('')
  const [searchResults, setSearchResults] = useState(null)

  useEffect(() => {
    fetchModels()
    fetchMetrics()
  }, [])

  const fetchModels = async () => {
    try {
      const res = await axios.get('/api/models')
      setModels(res.data)
      if (res.data.ollama.length > 0) setSelectedModelName(res.data.ollama[0])
    } catch (e) { console.error(e) }
  }

  const fetchMetrics = async () => {
    try {
      const res = await axios.get('/api/metrics')
      setMetrics(res.data)
    } catch (e) { console.error(e) }
  }

  const handleUpload = async () => {
    if (!uploadFiles.length) return
    setIsProcessing(true)
    const formData = new FormData()
    uploadFiles.forEach(file => formData.append('files', file))
    formData.append('model_type', selectedModelType)
    formData.append('model_name', selectedModelName)

    try {
      const res = await axios.post('/api/upload', formData)
      setUploadResults(res.data.results)
      fetchMetrics()
    } catch (e) {
      alert("Error: " + e.message)
    } finally {
      setIsProcessing(false)
    }
  }

  const handleEvaluate = async () => {
    setIsProcessing(true)
    try {
      const res = await axios.post('/api/evaluate?n_samples=3')
      setMetrics(res.data)
    } catch (e) {
      alert("Error: " + e.message)
    } finally {
      setIsProcessing(false)
    }
  }

  const handleSearch = async () => {
    if (!searchQuery) return
    setIsProcessing(true)
    try {
      const res = await axios.post(`/api/search?query=${searchQuery}`)
      setSearchResults(res.data)
    } catch (e) {
      console.error(e)
    } finally {
      setIsProcessing(false)
    }
  }

  return (
    <div className="app-container">
      <div className="sidebar">
        <div className="logo">LSFS v2.0</div>
        
        <div className={`nav-item ${view === 'dashboard' ? 'active' : ''}`} onClick={() => setView('dashboard')}>
          <Layers size={20} /> Dashboard
        </div>
        <div className={`nav-item ${view === 'indexing' ? 'active' : ''}`} onClick={() => setView('indexing')}>
          <Upload size={20} /> Semantic Indexing
        </div>
        <div className={`nav-item ${view === 'evaluator' ? 'active' : ''}`} onClick={() => setView('evaluator')}>
          <BarChart3 size={20} /> Comparison Suite
        </div>
        <div className={`nav-item ${view === 'search' ? 'active' : ''}`} onClick={() => setView('search')}>
          <Search size={20} /> Semantic Search
        </div>
      </div>

      <main className="main-content">
        {view === 'dashboard' && (
          <div>
            <h1>System Overview</h1>
            <div className="grid">
              <div className="card stat-card">
                <div className="stat-value">{metrics.length}</div>
                <div className="stat-label">Evaluated Models</div>
              </div>
              <div className="card stat-card">
                <div className="stat-value">{models.ollama.length + models.huggingface.length}</div>
                <div className="stat-label">Available Backends</div>
              </div>
              <div className="card stat-card">
                <div className="stat-value">{metrics.reduce((acc, curr) => acc + curr['F1 Score'], 0).toFixed(2)}</div>
                <div className="stat-label">Cumulative Accuracy</div>
              </div>
            </div>

            <div className="card">
              <h3>Latest Performance Metrics</h3>
              <table style={{ width: '100%', textAlign: 'left' }}>
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>F1 Score</th>
                    <th>Latency (s)</th>
                  </tr>
                </thead>
                <tbody>
                  {metrics.map((m, idx) => (
                    <tr key={idx}>
                      <td>{m.Model}</td>
                      <td>{m.Precision.toFixed(3)}</td>
                      <td>{m.Recall.toFixed(3)}</td>
                      <td>{m['F1 Score'].toFixed(3)}</td>
                      <td>{m['Avg Latency (s)'].toFixed(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {view === 'indexing' && (
          <div>
            <h1>Semantic Indexing</h1>
            <div className="grid">
              <div className="card">
                <h3>Settings</h3>
                <label>Backend Type</label>
                <select value={selectedModelType} onChange={(e) => setSelectedModelType(e.target.value)}>
                  <option value="ollama">Ollama</option>
                  <option value="huggingface">HuggingFace</option>
                </select>

                <label>Select Model</label>
                <select value={selectedModelName} onChange={(e) => setSelectedModelName(e.target.value)}>
                  {models[selectedModelType]?.map(m => <option key={m} value={m}>{m}</option>)}
                </select>

                <label>Upload Files</label>
                <input type="file" multiple onChange={(e) => setUploadFiles(Array.from(e.target.files))} />

                <button className="btn" onClick={handleUpload} disabled={isProcessing}>
                  {isProcessing ? 'Processing...' : 'Run Indexing'}
                </button>
              </div>

              <div className="card">
                <h3>Results</h3>
                {uploadResults.map((res, i) => (
                  <div key={i} className="result-item">
                    <strong>{res.filename}</strong> <span className="badge">{res.label}</span>
                    <p style={{ fontSize: '0.9rem', color: '#94a3b8' }}>{res.summary}</p>
                  </div>
                ))}
                {!uploadResults.length && <p>No files processed yet.</p>}
              </div>
            </div>
          </div>
        )}

        {view === 'evaluator' && (
          <div>
            <h1>Comparison Suite</h1>
            <div className="card">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <div>
                  <h3>Benchmark Models</h3>
                  <p>Run the comparative analysis on 20 Newsgroups and IMDb datasets.</p>
                </div>
                <button className="btn" onClick={handleEvaluate} disabled={isProcessing}>
                   <RefreshCw size={16} /> Run Benchmark
                </button>
              </div>
            </div>

            <div className="grid">
              <div className="card">
                <h3>Accuracy (F1 Score)</h3>
                <img src="/static/accuracy.png" alt="Accuracy" onError={(e) => e.target.style.display='none'} style={{ width: '100%', borderRadius: '0.5rem' }} />
              </div>
              <div className="card">
                <h3>Latency (s)</h3>
                <img src="/static/latency.png" alt="Latency" onError={(e) => e.target.style.display='none'} style={{ width: '100%', borderRadius: '0.5rem' }} />
              </div>
              <div className="card">
                <h3>Semantic Similarity</h3>
                <img src="/static/similarity.png" alt="Similarity" onError={(e) => e.target.style.display='none'} style={{ width: '100%', borderRadius: '0.5rem' }} />
              </div>
              <div className="card">
                <h3>RAM Consumption (MB)</h3>
                <img src="/static/memory.png" alt="Memory" onError={(e) => e.target.style.display='none'} style={{ width: '100%', borderRadius: '0.5rem' }} />
              </div>
            </div>
          </div>
        )}

        {view === 'search' && (
          <div>
            <h1>Semantic Search</h1>
            <div className="card">
              <div style={{ display: 'flex', gap: '1rem' }}>
                <input 
                  type="text" 
                  placeholder="Ask a question about your files..." 
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  onKeyPress={(e) => e.key === 'Enter' && handleSearch()}
                />
                <button className="btn" onClick={handleSearch} disabled={isProcessing}>Search</button>
              </div>
            </div>

            {searchResults && (
              <div className="card">
                <h3>Search Results</h3>
                {searchResults.results.map((res, i) => (
                  <div key={i} className="result-item">
                    <strong>{res.filename}</strong> - Relevance Score: {res.score.toFixed(3)}
                  </div>
                ))}
                <div style={{ marginTop: '1.5rem', padding: '1rem', background: 'rgba(99, 102, 241, 0.05)', borderRadius: '0.5rem', borderLeft: '4px solid var(--primary)' }}>
                  <strong>LLM Contextual Analysis:</strong>
                  <p>{searchResults.explanation}</p>
                </div>
              </div>
            )}
          </div>
        )}
      </main>
    </div>
  )
}

export default App
