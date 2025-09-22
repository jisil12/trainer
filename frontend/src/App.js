import React, { useState, useEffect, useRef } from 'react';
import './App.css';

function App() {
  // State for UI options
  const [studentModels, setStudentModels] = useState({});
  const [teacherModels, setTeacherModels] = useState({});
  const [methods, setMethods] = useState({});

  // State for user selections
  const [selectedStudentModel, setSelectedStudentModel] = useState('');
  const [selectedTeacherModel, setSelectedTeacherModel] = useState('');
  const [selectedMethod, setSelectedMethod] = useState('');
  const [datasetFile, setDatasetFile] = useState(null);
  const [modelUploadFile, setModelUploadFile] = useState(null);

  // State for job tracking
  const [jobId, setJobId] = useState(null);
  const [jobStatus, setJobStatus] = useState(null);
  const [jobProgress, setJobProgress] = useState(0);
  const [jobResult, setJobResult] = useState(null);
  const [downloadLink, setDownloadLink] = useState(null);
  const [error, setError] = useState(null);

  // State for evaluation
  const [evalStatus, setEvalStatus] = useState(null);
  const [evalProgress, setEvalProgress] = useState(0);
  const [evalResults, setEvalResults] = useState(null);
  const [evalSummary, setEvalSummary] = useState(null);
  const [showEvaluation, setShowEvaluation] = useState(false);

  // State for intelligence engine
  const [recommendedMethod, setRecommendedMethod] = useState('');

  const intervalRef = useRef(null);

  // Fetch options from backend on component mount
  useEffect(() => {
    const fetchOptions = async () => {
      try {
        const response = await fetch('/api/options');
        const data = await response.json();
        setStudentModels(data.student_models);
        setTeacherModels(data.teacher_models);
        setMethods(data.methods);
        // Set default model selections
        if (Object.values(data.student_models).length > 0) {
            setSelectedStudentModel(Object.values(data.student_models)[1]); // Default to second model
        }
        if (Object.values(data.teacher_models).length > 0) {
            setSelectedTeacherModel(Object.values(data.teacher_models)[0]);
        }
      } catch (err) { setError("Failed to fetch options from server."); }
    };
    fetchOptions();
  }, []);

  // Fetch recommendation when selected student model changes
  useEffect(() => {
    if (selectedStudentModel) {
      const fetchRecommendation = async () => {
        try {
          const response = await fetch(`/api/recommend?model_id=${selectedStudentModel}`);
          const data = await response.json();
          setRecommendedMethod(data.recommended_method);
          setSelectedMethod(data.recommended_method);
        } catch (err) { console.error("Failed to fetch recommendation."); }
      };
      fetchRecommendation();
    }
  }, [selectedStudentModel]);

  // Poll for job status
  useEffect(() => {
    if (jobId && jobStatus !== 'COMPLETED' && jobStatus !== 'FAILED') {
      intervalRef.current = setInterval(async () => {
        try {
          const response = await fetch(`/api/job-status/${jobId}`);
          if (!response.ok) throw new Error('Failed to get job status.');
          const data = await response.json();
          setJobStatus(data.status);
          setJobProgress(data.progress || 0);
          if (data.status === 'COMPLETED' || data.status === 'FAILED') {
            setJobResult(data.result);
            if (data.download_path) setDownloadLink(`/api/download-model/${jobId}`);
            clearInterval(intervalRef.current);
          }
        } catch (err) { setError(err.message); clearInterval(intervalRef.current); }
      }, 3000);
    }
    return () => clearInterval(intervalRef.current);
  }, [jobId, jobStatus]);

  // Poll for evaluation status
  useEffect(() => {
    if (jobId && evalStatus === 'RUNNING') {
      const evalInterval = setInterval(async () => {
        try {
          const response = await fetch(`/api/evaluation-status/${jobId}`);
          if (!response.ok) throw new Error('Failed to get evaluation status.');
          const data = await response.json();
          setEvalStatus(data.eval_status);
          setEvalProgress(data.eval_progress || 0);
          if (data.eval_status === 'COMPLETED') {
            setEvalResults(data.eval_results);
            setEvalSummary(data.eval_summary);
            clearInterval(evalInterval);
          } else if (data.eval_status === 'FAILED') {
            setError(data.eval_error || 'Evaluation failed');
            clearInterval(evalInterval);
          }
        } catch (err) {
          setError(err.message);
          clearInterval(evalInterval);
        }
      }, 3000);
      return () => clearInterval(evalInterval);
    }
  }, [jobId, evalStatus]);

  const handleSubmit = async (e) => {
    e.preventDefault();
    let isInvalid = !selectedStudentModel || !selectedMethod || !datasetFile ||
                    (selectedStudentModel === 'local_upload' && !modelUploadFile) ||
                    (selectedMethod === 'kd' && !selectedTeacherModel);
    if (isInvalid) { setError("Please fill all required fields for the selected method."); return; }

    setError(null); setJobId(null); setJobStatus(null); setJobProgress(0); setJobResult(null); setDownloadLink(null);

    const formData = new FormData();
    formData.append('student_model_id', selectedStudentModel);
    formData.append('optimization_method', selectedMethod);
    formData.append('dataset_file', datasetFile);
    if (selectedMethod === 'kd') {
        formData.append('teacher_model_id', selectedTeacherModel);
    }
    if (selectedStudentModel === 'local_upload' && modelUploadFile) {
        formData.append('model_upload_file', modelUploadFile);
    }

    try {
      const response = await fetch('/api/start-training', { method: 'POST', body: formData });
      if (!response.ok) {
          const errData = await response.json();
          throw new Error(errData.detail || 'Failed to start training job.');
      }
      const data = await response.json();
      setJobId(data.job_id);
      setJobStatus('QUEUED');
    } catch (err) { setError(err.message); }
  };

  const handleStartEvaluation = async () => {
    if (!jobId || jobStatus !== 'COMPLETED') {
      setError('Training must be completed before evaluation');
      return;
    }

    try {
      setError(null);
      setEvalStatus('QUEUED');
      setEvalProgress(0);
      setEvalResults(null);
      setEvalSummary(null);
      setShowEvaluation(true);

      const response = await fetch(`/api/start-evaluation/${jobId}`, { method: 'POST' });
      if (!response.ok) {
        const errData = await response.json();
        throw new Error(errData.detail || 'Failed to start evaluation');
      }

      setEvalStatus('RUNNING');
    } catch (err) {
      setError(err.message);
      setEvalStatus('FAILED');
    }
  };

  const isFormDisabled = jobId && jobStatus !== 'COMPLETED' && jobStatus !== 'FAILED';

  return (
    <div className="App">
      <header className="App-header">
        <h1>🚀 SmartTrain</h1>
        <p>An Automated Platform for Optimizing Small Language Models</p>

        <form onSubmit={handleSubmit} className="upload-form">
          <div className="form-group">
            <label>1. Select Optimization Method</label>
            <select value={selectedMethod} onChange={(e) => setSelectedMethod(e.target.value)} disabled={isFormDisabled}>
              {Object.entries(methods).map(([id, name]) => (
                <option key={id} value={id}>
                  {name} {id === recommendedMethod && '⭐ Recommended'}
                </option>
              ))}
            </select>
          </div>

          {selectedMethod === 'kd' && (
            <div className="form-group">
              <label>2. Select Teacher Model (Larger)</label>
              <select value={selectedTeacherModel} onChange={(e) => setSelectedTeacherModel(e.target.value)} disabled={isFormDisabled}>
                {Object.entries(teacherModels).map(([name, id]) => (<option key={id} value={id}>{name}</option>))}
              </select>
            </div>
          )}

          <div className="form-group">
            <label>{selectedMethod === 'kd' ? '3. Select Student Model (Smaller)' : '2. Select Base Model'}</label>
            <select value={selectedStudentModel} onChange={(e) => setSelectedStudentModel(e.target.value)} disabled={isFormDisabled}>
              {Object.entries(studentModels).map(([name, id]) => (<option key={id} value={id}>{name}</option>))}
            </select>
          </div>

          {selectedStudentModel === 'local_upload' && (
            <div className="form-group indented">
                <label>Upload Your Student Model (.zip)</label>
                <input type="file" accept=".zip" onChange={(e) => setModelUploadFile(e.target.files[0])} disabled={isFormDisabled} />
            </div>
          )}

          <div className="form-group">
            <label>{selectedMethod === 'kd' ? '4. Upload Dataset (CSV)' : '3. Upload Dataset (CSV)'}</label>
            <input type="file" accept=".csv" onChange={(e) => setDatasetFile(e.target.files[0])} disabled={isFormDisabled} />
          </div>

          <button type="submit" disabled={isFormDisabled}>
            {isFormDisabled ? 'Optimizing...' : 'Start Optimization'}
          </button>
        </form>

        {error && <p className="error-message">{error}</p>}

        {jobId && (
          <div className="status-container">
            <h2>Optimization Status</h2>
            <p><strong>Job ID:</strong> {jobId}</p>
            <p><strong>Status:</strong> <span className={`status ${jobStatus}`}>{jobStatus || 'Initializing...'}</span></p>
            <div className="progress-bar-container">
              <div className="progress-bar" style={{ width: `${jobProgress}%` }}>
                {jobProgress > 0.1 ? `${jobProgress}%` : ''}
              </div>
            </div>
            {jobResult && (
              <div className="result-container">
                <h3>🎉 {(jobStatus === 'COMPLETED') ? 'Optimization Complete!' : 'Optimization Failed'}</h3>
                <p>{jobResult}</p>
                {downloadLink && jobStatus === 'COMPLETED' && (
                  <div className="download-section">
                    <a href={downloadLink} className="download-button">
                      Download Optimized Model (.zip)
                    </a>
                    <button
                      onClick={handleStartEvaluation}
                      className="evaluate-button"
                      disabled={evalStatus === 'RUNNING'}
                    >
                      {evalStatus === 'RUNNING' ? 'Evaluating...' : '📊 Evaluate Model Performance'}
                    </button>
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {showEvaluation && (
          <div className="evaluation-container">
            <h2>📊 Model Performance Evaluation</h2>
            <p><strong>Status:</strong> <span className={`status ${evalStatus}`}>{evalStatus || 'Initializing...'}</span></p>

            {evalStatus === 'RUNNING' && (
              <div className="progress-bar-container">
                <div className="progress-bar" style={{ width: `${evalProgress}%` }}>
                  {evalProgress > 0.1 ? `${evalProgress}%` : ''}
                </div>
                <p className="eval-progress-text">
                  {evalProgress < 30 ? 'Setting up evaluation...' :
                   evalProgress < 80 ? 'Comparing models...' :
                   evalProgress < 95 ? 'Generating report...' : 'Finalizing results...'}
                </p>
              </div>
            )}

            {evalStatus === 'COMPLETED' && evalResults && (
              <div className="evaluation-results">
                <h3>🎉 Evaluation Complete!</h3>

                <div className="metrics-grid">
                  <div className="metric-card">
                    <h4>📈 Quality Improvements</h4>
                    <div className="metric-item">
                      <span>Semantic Similarity:</span>
                      <span className={evalResults.comparison.semantic_similarity_improvement > 0 ? 'improvement' : 'no-change'}>
                        {evalResults.comparison.semantic_similarity_improvement > 0 ? '+' : ''}
                        {(evalResults.comparison.semantic_similarity_improvement * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="metric-item">
                      <span>Coherence:</span>
                      <span className={evalResults.comparison.coherence_improvement > 0 ? 'improvement' : 'no-change'}>
                        {evalResults.comparison.coherence_improvement > 0 ? '+' : ''}
                        {(evalResults.comparison.coherence_improvement * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="metric-item">
                      <span>Relevance:</span>
                      <span className={evalResults.comparison.relevance_improvement > 0 ? 'improvement' : 'no-change'}>
                        {evalResults.comparison.relevance_improvement > 0 ? '+' : ''}
                        {(evalResults.comparison.relevance_improvement * 100).toFixed(1)}%
                      </span>
                    </div>
                  </div>

                  <div className="metric-card">
                    <h4>⚡ Efficiency Gains</h4>
                    <div className="metric-item">
                      <span>Parameter Reduction:</span>
                      <span className="improvement">{evalResults.comparison.parameter_reduction_percentage.toFixed(1)}%</span>
                    </div>
                    <div className="metric-item">
                      <span>Memory Savings:</span>
                      <span className="improvement">{evalResults.comparison.memory_savings_mb.toFixed(1)} MB</span>
                    </div>
                    <div className="metric-item">
                      <span>Perplexity Change:</span>
                      <span className={evalResults.comparison.perplexity_improvement > 0 ? 'improvement' : 'no-change'}>
                        {evalResults.comparison.perplexity_improvement > 0 ? '-' : '+'}
                        {Math.abs(evalResults.comparison.perplexity_improvement).toFixed(2)}
                      </span>
                    </div>
                  </div>

                  <div className="metric-card">
                    <h4>🏆 Overall Score</h4>
                    <div className="overall-score">
                      <div className="score-circle">
                        <span className="score-number">{(evalResults.comparison.overall_improvement_score * 100).toFixed(0)}%</span>
                        <span className="score-label">Improvement</span>
                      </div>
                    </div>
                  </div>
                </div>

                <div className="sample-responses">
                  <h4>📝 Sample Response Comparison</h4>
                  {evalResults.detailed_responses && evalResults.detailed_responses.slice(0, 2).map((response, idx) => (
                    <div key={idx} className="response-comparison">
                      <div className="question"><strong>Q:</strong> {response.question}</div>
                      <div className="responses">
                        <div className="base-response">
                          <h5>Original Model:</h5>
                          <p>"{response.base_response}"</p>
                          <small>Quality Score: {(Object.values(response.base_quality_scores).reduce((a, b) => a + b, 0) / 4 * 100).toFixed(0)}%</small>
                        </div>
                        <div className="optimized-response">
                          <h5>Optimized Model:</h5>
                          <p>"{response.optimized_response}"</p>
                          <small>Quality Score: {(Object.values(response.optimized_quality_scores).reduce((a, b) => a + b, 0) / 4 * 100).toFixed(0)}%</small>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>

                <div className="evaluation-actions">
                  <a href={`/api/download-evaluation/${jobId}`} className="download-button">
                    📄 Download Full Evaluation Report
                  </a>
                  <button onClick={() => setShowEvaluation(false)} className="close-button">
                    Close Evaluation
                  </button>
                </div>
              </div>
            )}

            {evalStatus === 'FAILED' && (
              <div className="evaluation-error">
                <h3>❌ Evaluation Failed</h3>
                <p>There was an error during the evaluation process. Please try again.</p>
                <button onClick={handleStartEvaluation} className="retry-button">
                  Retry Evaluation
                </button>
              </div>
            )}
          </div>
        )}
      </header>
    </div>
  );
}

export default App;

