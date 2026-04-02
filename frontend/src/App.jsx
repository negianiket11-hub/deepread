import { useState, useRef } from 'react'
import { jsPDF } from 'jspdf'
import './App.css'

export default function App() {
  const [pdfFile, setPdfFile]         = useState(null)
  const [bookName, setBookName]       = useState('')
  const [maxChunks, setMaxChunks]     = useState(10)
  const [results, setResults]         = useState([])
  const [status, setStatus]           = useState('idle')
  const [errorMsg, setErrorMsg]       = useState('')
  const [totalInBook, setTotalInBook] = useState(0)
  const fileInputRef                  = useRef()

  const handleFileChange = (e) => {
    const file = e.target.files[0]
    if (!file) return
    if (file.type !== 'application/pdf') {
      alert('Please select a PDF file.')
      e.target.value = ''
      return
    }
    setPdfFile(file)
    if (!bookName) setBookName(file.name.replace(/\.pdf$/i, ''))
  }

  const handleAnalyse = async () => {
    if (!pdfFile) return
    setResults([])
    setStatus('loading')
    setErrorMsg('')

    const formData = new FormData()
    formData.append('pdf', pdfFile)
    formData.append('book_name', bookName || pdfFile.name)
    formData.append('max_chunks', maxChunks)

    try {
      const response = await fetch('http://localhost:5000/analyse', {
        method: 'POST',
        body: formData,
      })

      const data = await response.json()

      if (!response.ok || data.error) {
        setStatus('error')
        setErrorMsg(data.error || `Server error (${response.status})`)
        return
      }

      setResults(data.results)
      setTotalInBook(data.total_in_book || data.results.length)
      setStatus('done')

    } catch (err) {
      setStatus('error')
      setErrorMsg('Cannot connect to backend. Make sure Flask is running on port 5000.')
    }
  }

  // Regex-based parser — order-independent, handles section text containing other key names
  const parseAnalysis = (text) => {
    const s = { SIMPLE: '', DEEP: '', EXAMPLE: '', CONTEXT: '' }
    const pattern = /(?:^|\n)(SIMPLE|DEEP|EXAMPLE|CONTEXT):\s*([\s\S]*?)(?=\n(?:SIMPLE|DEEP|EXAMPLE|CONTEXT):|$)/g
    let match
    while ((match = pattern.exec(text)) !== null) {
      s[match[1]] = match[2].trim()
    }
    return s
  }

  const downloadPDF = () => {
    if (!results.length) return
    const doc   = new jsPDF()
    const pageW = doc.internal.pageSize.getWidth()
    const pageH = doc.internal.pageSize.getHeight()
    const margin = 15
    const maxW   = pageW - margin * 2
    let y = 20

    const addText = (text, size, bold, color) => {
      doc.setFontSize(size)
      doc.setFont('helvetica', bold ? 'bold' : 'normal')
      doc.setTextColor(...color)
      const lines    = doc.splitTextToSize(text, maxW)
      const lineH    = size * 0.45
      const blockH   = lines.length * lineH + 2
      if (y + blockH > pageH - margin) { doc.addPage(); y = 20 }
      doc.text(lines, margin, y)
      y += blockH
    }

    addText(`${bookName || 'Book'} — Full Analysis`, 18, true, [30, 30, 30])
    addText(`Passages analysed: ${results.length}`, 11, false, [100, 100, 100])
    y += 6

    results.forEach((r, idx) => {
      if (y > pageH - margin) { doc.addPage(); y = 20 }
      addText(`Passage ${idx + 1}`, 13, true, [60, 60, 200])
      addText(r.passage, 10, false, [80, 80, 80])
      y += 2
      const s      = parseAnalysis(r.analysis || '')
      const labels = { SIMPLE: [0,128,0], DEEP: [180,0,0], EXAMPLE: [0,100,180], CONTEXT: [130,60,0] }
      Object.entries(labels).forEach(([key, color]) => {
        if (s[key]) {
          addText(`${key}:`, 11, true, color)
          addText(s[key], 10, false, [40, 40, 40])
          y += 1
        }
      })
      y += 6
    })

    doc.save(`${bookName || 'deepread'}_analysis.pdf`)
  }

  return (
    <div className="app">
      <header>
        <h1>DeepRead</h1>
        <p>Upload any book PDF and get deep analysis of every passage</p>
      </header>

      <div className="upload-box">
        <div className="file-row">
          <div className={`drop-zone ${pdfFile ? 'has-file' : ''}`} onClick={() => fileInputRef.current.click()}>
            {pdfFile ? `📄 ${pdfFile.name}` : '📂 Click to upload PDF'}
            <input ref={fileInputRef} type="file" accept=".pdf" hidden onChange={handleFileChange} />
          </div>
          <input
            className="book-input"
            type="text"
            placeholder="Book title (optional)"
            value={bookName}
            onChange={e => setBookName(e.target.value)}
          />
        </div>
        <div className="chunks-row">
          <label>Passages to analyse:</label>
          <select value={maxChunks} onChange={e => setMaxChunks(Number(e.target.value))}>
            <option value={5}>5 (fastest ~20 min)</option>
            <option value={10}>10 (~40 min)</option>
            <option value={20}>20 (~1.5 hrs)</option>
            <option value={50}>50 (~3 hrs)</option>
          </select>
        </div>
        <button className="analyse-btn" onClick={handleAnalyse} disabled={!pdfFile || status === 'loading'}>
          {status === 'loading' ? 'Analysing... please wait' : 'Analyse Book'}
        </button>
      </div>

      {status === 'loading' && (
        <div className="progress-box">
          <div className="progress-bar">
            <div className="progress-fill" style={{ width: '100%', animation: 'pulse 1.5s infinite' }} />
          </div>
          <p>Processing {maxChunks} passages... (~{maxChunks * 4} mins on CPU)</p>
        </div>
      )}

      {status === 'error' && <div className="error-box">❌ {errorMsg}</div>}

      {results.length > 0 && (
        <>
          <div className="results-header">
            <h2>{results.length} passages analysed {totalInBook > results.length ? `(${totalInBook} total in book)` : ''}</h2>
            {status === 'done' && (
              <button className="download-btn" onClick={downloadPDF}>⬇ Download PDF</button>
            )}
          </div>

          <div className="reader-layout">
            {results.map((r, idx) => {
              const s = parseAnalysis(r.analysis || '')
              return (
                <div key={idx} className="passage-row">
                  <div className="passage-col">
                    <span className="para-num">{idx + 1}</span>
                    <p className="passage-para">{r.passage}</p>
                  </div>

                  <div className="analysis-col">
                    <div className="analysis-label">Reading Guide</div>
                    <div className="analysis-flow">
                      {s.SIMPLE && (
                        <div className="flow-item simple">
                          <div className="flow-header">
                            <div className="flow-dot simple-dot" />
                            <span>In plain words</span>
                          </div>
                          <p>{s.SIMPLE}</p>
                        </div>
                      )}
                      {s.DEEP && (
                        <div className="flow-item deep">
                          <div className="flow-header">
                            <div className="flow-dot deep-dot" />
                            <span>Deeper meaning</span>
                          </div>
                          <p>{s.DEEP}</p>
                        </div>
                      )}
                      {s.EXAMPLE && (
                        <div className="flow-item example">
                          <div className="flow-header">
                            <div className="flow-dot example-dot" />
                            <span>Real world</span>
                          </div>
                          <p>{s.EXAMPLE}</p>
                        </div>
                      )}
                      {s.CONTEXT && (
                        <div className="flow-item context">
                          <div className="flow-header">
                            <div className="flow-dot context-dot" />
                            <span>In the book</span>
                          </div>
                          <p>{s.CONTEXT}</p>
                        </div>
                      )}
                    </div>
                  </div>
                </div>
              )
            })}
          </div>
        </>
      )}
    </div>
  )
}
