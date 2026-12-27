"use client";

import { useState, useRef, useEffect, useMemo } from "react";
import dynamic from "next/dynamic";
import {
  UploadCloud, Layers, Sparkles, Image as ImageIcon, Camera, Loader2,
  Mic, Square, Network, Eye, EyeOff, Play, Pause, X
} from "lucide-react";

// Force Graph requires no SSR
const ForceGraph2D = dynamic(() => import("react-force-graph-2d"), { ssr: false });

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:5000";

const factText = (f: any) => f.text ? `${f.time_s}s: ${f.text}` : `${f.subject} → ${f.predicate} → ${f.object}`;

export default function Home() {
  const [activeTab, setActiveTab] = useState<"perception" | "reasoning">("perception");

  // Settings & Image States
  const [modelChoice, setModelChoice] = useState("after");
  const [imageFile, setImageFile] = useState<File | null>(null);
  const [imagePreview, setImagePreview] = useState<string | null>(null);
  const [isVideo, setIsVideo] = useState(false);
  const [temporalContext, setTemporalContext] = useState("");

  const [isPerceiving, setIsPerceiving] = useState(false);
  const [perceptionData, setPerceptionData] = useState<any>(null);

  // UI Display States
  const [showDetections, setShowDetections] = useState(false);
  const [dataView, setDataView] = useState<"table_raw" | "table_refined" | "table_enriched" | "graph">("table_enriched");

  // Detections Canvas refs
  const imgRef = useRef<HTMLImageElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  // Audio Recording States
  const [isRecording, setIsRecording] = useState(false);
  const [isReasoning, setIsReasoning] = useState(false);
  const [reasoningResult, setReasoningResult] = useState<any>(null);
  const [reasoningError, setReasoningError] = useState<string | null>(null);
  const [typedQuestion, setTypedQuestion] = useState("");
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);

  // Custom Playback State
  const [isPlaying, setIsPlaying] = useState(false);
  const audioRef = useRef<HTMLAudioElement | null>(null);

  // Sync Audio Object
  useEffect(() => {
    if (reasoningResult?.audio_url) {
      if (!audioRef.current) {
        audioRef.current = new Audio();
        audioRef.current.onended = () => setIsPlaying(false);
      }
      audioRef.current.src = `${API_URL}${reasoningResult.audio_url}`;
    }
  }, [reasoningResult]);

  const togglePlay = () => {
    if (!audioRef.current) return;
    if (isPlaying) {
      audioRef.current.pause();
      setIsPlaying(false);
    } else {
      audioRef.current.play();
      setIsPlaying(true);
    }
  };

  const endPlayback = () => {
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current.currentTime = 0;
    }
    setReasoningResult(null);
    setIsPlaying(false);
  };


  // ---- Image Processing ---- //
  const handleImageChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      const file = e.target.files[0];
      setImageFile(file);
      setImagePreview(URL.createObjectURL(file));
      setIsVideo(file.type.startsWith("video/"));
      setPerceptionData(null);
      setReasoningResult(null);
      setShowDetections(false);
      setTemporalContext("");
    }
  };

  const processImagePipeline = async () => {
    if (!imageFile) return;
    setIsPerceiving(true);

    try {
      const formData = new FormData();
      formData.append(isVideo ? "video" : "image", imageFile);
      formData.append("model_choice", modelChoice);

      const endpoint = isVideo ? `${API_URL}/api/perceive_video` : `${API_URL}/api/perceive`;

      const response = await fetch(endpoint, {
        method: "POST",
        body: formData
      });

      const data = await response.json();
      if (response.ok) {
        setPerceptionData(data);
        setReasoningResult(null);
        setReasoningError(null);
        if (data.temporal_context) setTemporalContext(data.temporal_context);
        setShowDetections(!isVideo); // Draw boxes mainly for static images
      } else {
        alert("Error in Perception Pipeline: " + data.error);
      }
    } catch (error) {
      console.error(error);
      alert("Failed to connect to backend");
    } finally {
      setIsPerceiving(false);
    }
  };

  // Draw Bounding Boxes
  useEffect(() => {
    if (!showDetections || !perceptionData?.raw_triplets || !imagePreview) {
      if (canvasRef.current) {
        const ctx = canvasRef.current.getContext('2d');
        if (ctx) ctx.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
      }
      return;
    }

    const drawBoxes = () => {
      const img = imgRef.current;
      const canvas = canvasRef.current;
      if (!img || !canvas) return;

      canvas.width = img.clientWidth;
      canvas.height = img.clientHeight;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      // Calculate scale relative to original image size
      const scaleX = img.clientWidth / img.naturalWidth;
      const scaleY = img.clientHeight / img.naturalHeight;

      const drawnBoxes = new Set();

      perceptionData.raw_triplets.forEach((t: any) => {
        const drawBox = (bbox: number[], label: string, color: string) => {
          if (!bbox || bbox.length !== 4) return;
          const key = bbox.join(',');
          if (drawnBoxes.has(key)) return;
          drawnBoxes.add(key);

          const [x1, y1, x2, y2] = bbox;
          const rectX = x1 * scaleX;
          const rectY = y1 * scaleY;
          const rectW = (x2 - x1) * scaleX;
          const rectH = (y2 - y1) * scaleY;

          ctx.strokeStyle = color;
          ctx.lineWidth = 3;
          ctx.strokeRect(rectX, rectY, rectW, rectH);

          ctx.fillStyle = color;
          ctx.font = '14px Inter';
          const textWidth = ctx.measureText(label).width;
          ctx.fillRect(rectX, rectY - 20, textWidth + 8, 20);
          ctx.fillStyle = 'white';
          ctx.fillText(label, rectX + 4, rectY - 5);
        };

        drawBox(t.bbox_subject, t.subject, '#ef4444'); // Red for subject
        if (t.object !== "scene") drawBox(t.bbox_object, t.object, '#3b82f6'); // Blue for object
      });
    };

    // Draw when image load completes or dependencies change
    if (imgRef.current && imgRef.current.complete) {
      drawBoxes();
    } else if (imgRef.current) {
      imgRef.current.onload = drawBoxes;
    }

    // Resize event listener for responsive canvas resizing
    window.addEventListener('resize', drawBoxes);
    return () => window.removeEventListener('resize', drawBoxes);
  }, [showDetections, perceptionData, imagePreview]);

  // ---- Graph Construction Logic ---- //
  const graphData = useMemo(() => {
    if (!perceptionData?.enriched_triplets) return { nodes: [], links: [] };
    const nodesMap = new Map();
    const links: any[] = [];

    perceptionData.enriched_triplets.forEach((t: any) => {
      if (!nodesMap.has(t.subject)) {
        nodesMap.set(t.subject, { id: t.subject, group: 1 });
      }
      if (!nodesMap.has(t.object)) {
        nodesMap.set(t.object, { id: t.object, group: 2 });
      }
      links.push({
        source: t.subject,
        target: t.object,
        label: t.predicate,
        value: t.confidence || 0.5
      });
    });

    return {
      nodes: Array.from(nodesMap.values()),
      links: links
    };
  }, [perceptionData]);


  // ---- Audio Recording Logic ---- //
  const handleAudioRecord = async () => {
    if (isRecording) {
      if (mediaRecorderRef.current) {
        mediaRecorderRef.current.stop();
        setIsRecording(false);
      }
    } else {
      setReasoningResult(null);
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        const mediaRecorder = new MediaRecorder(stream);
        mediaRecorderRef.current = mediaRecorder;
        audioChunksRef.current = [];

        mediaRecorder.ondataavailable = (e) => {
          if (e.data.size > 0) audioChunksRef.current.push(e.data);
        };

        mediaRecorder.onstop = async () => {
          const audioBlob = new Blob(audioChunksRef.current, { type: mediaRecorder.mimeType });
          stream.getTracks().forEach(track => track.stop());
          await submitQuestion({ audio: audioBlob });
        };

        mediaRecorder.start();
        setIsRecording(true);
      } catch (err) {
        console.error("Error accessing mic:", err);
        alert("Microphone access denied or error occurred.");
      }
    }
  };

  const submitQuestion = async ({ audio, text }: { audio?: Blob; text?: string }) => {
    if (!perceptionData?.scene_id) return;
    if (audioRef.current) audioRef.current.pause();
    setIsPlaying(false);
    setReasoningResult(null);
    setReasoningError(null);
    setIsReasoning(true);

    try {
      const formData = new FormData();
      if (audio) formData.append("audio", audio, "question");
      if (text) formData.append("question", text);
      formData.append("scene_id", perceptionData.scene_id);

      const response = await fetch(`${API_URL}/api/reason`, {
        method: "POST",
        body: formData
      });

      const data = await response.json();
      if (response.ok) {
        setReasoningResult(data);
      } else {
        setReasoningError(data.error);
      }
    } catch (err) {
      console.error(err);
      setReasoningError("Failed to connect to the reasoning engine.");
    } finally {
      setIsReasoning(false);
    }
  };

  // ---- Renders ---- //
  const renderTable = (data: any[]) => (
    <div className="table-container">
      <table className="data-table">
        <thead>
          <tr>
            <th>Subject</th>
            <th>Predicate</th>
            <th>Object</th>
            <th>Confidence</th>
          </tr>
        </thead>
        <tbody>
          {data?.map((row, i) => (
            <tr key={i}>
              <td><span className="badge" style={{ color: '#ef4444', backgroundColor: 'rgba(239, 68, 68, 0.15)' }}>{row.subject}</span></td>
              <td style={{ fontWeight: 500, color: 'var(--text-primary)' }}>{row.predicate}</td>
              <td><span className="badge" style={{ color: '#3b82f6', backgroundColor: 'rgba(59, 130, 246, 0.15)' }}>{row.object}</span></td>
              <td>
                <div className="confidence-bar">
                  <span>{(row.confidence * 100).toFixed(0)}%</span>
                  <div className="confidence-track">
                    <div className="confidence-fill" style={{ width: `${Math.min(100, row.confidence * 100)}%` }}></div>
                  </div>
                </div>
              </td>
            </tr>
          ))}
          {(!data || data.length === 0) && (
            <tr><td colSpan={4} style={{ textAlign: 'center', padding: '2rem' }}>No relations detected.</td></tr>
          )}
        </tbody>
      </table>
    </div>
  );

  return (
    <div className="container">
      <header className="auth-header">
        <div className="logo-area">
          <img src="/3.png" className="app-logo" alt="logo" onError={(e) => { e.currentTarget.style.display = 'none' }} />
          <h1 className="gradient-text">Project Astrion</h1>
        </div>

        <div className="navigation-tabs">
          <button
            className={`nav-tab ${activeTab === 'perception' ? 'active' : ''}`}
            onClick={() => setActiveTab("perception")}
          >
            Scene Perception
          </button>
          <button
            className={`nav-tab ${activeTab === 'reasoning' ? 'active' : ''}`}
            onClick={() => setActiveTab("reasoning")}
          >
            Interrogation & Reasoning
          </button>
        </div>
      </header>

      {/* --- PAGE 1: SCENE PERCEPTION --- */}
      {activeTab === "perception" && (
        <div className="panel two-col-layout">
          <div className="card">
            <div className="card-title">
              <div className="card-title-left">
                <Camera color="var(--accent-blue)" />
                <span>1. Scene Perception</span>
              </div>

              {imagePreview && (
                <div className="toggle-container">
                  <span>{showDetections ? <Eye size={18} /> : <EyeOff size={18} />}</span>
                  <label className="toggle-switch">
                    <input type="checkbox" checked={showDetections} onChange={(e) => setShowDetections(e.target.checked)} />
                    <span className="slider"></span>
                  </label>
                </div>
              )}
            </div>

            <div style={{ marginBottom: '0.5rem' }}>
              <div className="radio-group" onChange={(e) => {
                setModelChoice((e.target as HTMLInputElement).value);
                setPerceptionData(null);
              }}>
                <label className="radio-label">
                  <input type="radio" value="after" name="model" defaultChecked />
                  <span>After Augmentation (yolo26n/New)</span>
                </label>
                <label className="radio-label">
                  <input type="radio" value="before" name="model" />
                  <span>Before Augmentation (yolo26n/Old)</span>
                </label>
              </div>
            </div>

            {!imagePreview ? (
              <label className="upload-zone" style={{ flexGrow: 1, justifyContent: 'center' }}>
                <UploadCloud size={48} color="var(--text-secondary)" />
                <span style={{ fontWeight: 500, fontSize: '1.1rem' }}>Select or drag image/video here</span>
                <p>Limit 200MB • JPG, PNG, WEBP, MP4, WEBM</p>
                <input type="file" accept="image/*,video/mp4,video/webm" onChange={handleImageChange} />
              </label>
            ) : (
              <div className="image-canvas-container">
                {isVideo ? (
                  <video src={imagePreview} controls style={{ maxWidth: '100%', maxHeight: '600px' }} />
                ) : (
                  <>
                    <img ref={imgRef} src={imagePreview} alt="Selected scene" />
                    <canvas ref={canvasRef} />
                  </>
                )}
              </div>
            )}

            {imageFile && (
              <div style={{ display: 'flex', gap: '1rem' }}>
                <button className="button" style={{ flex: 1 }} onClick={() => { setImageFile(null); setImagePreview(null); setPerceptionData(null); }}>
                  Reset
                </button>
                <button
                  className="button"
                  onClick={processImagePipeline}
                  disabled={isPerceiving}
                  style={{ flex: 3 }}
                >
                  {isPerceiving ? <Loader2 className="loading-spinner" /> : <ImageIcon size={20} />}
                  {isPerceiving ? 'Constructing Graph...' : 'Execute Pipeline'}
                </button>
              </div>
            )}
          </div>

          <div className="card">
            <div className="card-title">
              <div className="card-title-left">
                <Layers color="var(--accent-purple)" />
                <span>2. Knowledge Layer</span>
              </div>
            </div>

            {!perceptionData ? (
              <div style={{ flexGrow: 1, display: 'flex', alignItems: 'center', justifyContent: 'center', color: 'var(--text-secondary)', border: '1px dashed var(--border-color)', borderRadius: '12px' }}>
                Execute the pipeline to populate knowledge graphs.
              </div>
            ) : (
              <>
                {perceptionData.warnings?.map((w: string) => <div className="notice" key={w}>{w}</div>)}
                {temporalContext && (
                  <details className="evidence">
                    <summary>Video timeline ({perceptionData.frames_processed} frames analysed)</summary>
                    <pre>{temporalContext}</pre>
                  </details>
                )}
                <div className="sub-tabs">
                  <button className={`sub-tab ${dataView === 'table_raw' ? 'active' : ''}`} onClick={() => setDataView('table_raw')}>Raw (Detected)</button>
                  <button className={`sub-tab ${dataView === 'table_refined' ? 'active' : ''}`} onClick={() => setDataView('table_refined')}>Refined</button>
                  <button className={`sub-tab ${dataView === 'table_enriched' ? 'active' : ''}`} onClick={() => setDataView('table_enriched')}>Enriched</button>
                  <button className={`sub-tab ${dataView === 'graph' ? 'active' : ''}`} onClick={() => setDataView('graph')}><Network size={16} style={{ display: 'inline', marginBottom: '-3px', marginRight: '5px' }} /> Neo4j Vector View</button>
                </div>

                {dataView === 'table_raw' && renderTable(perceptionData.raw_triplets)}
                {dataView === 'table_refined' && renderTable(perceptionData.refined_triplets)}
                {dataView === 'table_enriched' && renderTable(perceptionData.enriched_triplets)}

                {dataView === 'graph' && (
                  <div className="graph-wrapper">
                    <ForceGraph2D
                      graphData={graphData}
                      nodeLabel="id"
                      nodeAutoColorBy="group"
                      linkDirectionalArrowLength={3.5}
                      linkDirectionalArrowRelPos={1}
                      linkLabel="label"
                      backgroundColor="#000000"
                      linkWidth={2}
                      width={800} // Let it fill via css
                    />
                  </div>
                )}
              </>
            )}
          </div>
        </div>
      )}

      {/* --- PAGE 2: INTERROGATION --- */}
      {activeTab === "reasoning" && (
        <div className="panel">
          {!perceptionData ? (
            <div style={{ padding: '4rem', textAlign: 'center', backgroundColor: 'var(--bg-secondary)', borderRadius: '12px', color: 'var(--text-secondary)' }}>
              Please run Scene Perception on an image first.
            </div>
          ) : (
            <div className="reasoning-center">

              <div style={{ textAlign: 'center', maxWidth: '600px', marginBottom: '1rem' }}>
                <Sparkles size={32} color="var(--accent-purple)" style={{ marginBottom: '1rem' }} />
                <h2 style={{ fontSize: '2rem', marginBottom: '0.5rem' }}>Ask Astrion</h2>
                <p style={{ color: 'var(--text-secondary)', fontSize: '1.1rem' }}>
                  Tap the center circle to speak, or type your question. The neural agent will interpret your voice logically over the Enriched Scene Graph.
                </p>
              </div>

              <div className="mic-wrapper">
                <button
                  className={`chatgpt-mic ${isRecording ? 'listening' : ''}`}
                  onClick={handleAudioRecord}
                  disabled={isReasoning}
                >
                  {isReasoning ? <Loader2 size={36} className="loading-spinner" /> : (
                    isRecording ? <Square size={32} /> : <Mic size={36} />
                  )}
                </button>
                <div className="ring ring-1"></div>
                <div className="ring ring-2"></div>
                <div className="ring ring-3"></div>
              </div>

              <div className="status-text">
                {isRecording ? "Listening..." : (isReasoning ? "Reasoning & Compiling Cypher..." : "Tap to Speak")}
              </div>

              <form
                className="question-form"
                onSubmit={(e) => {
                  e.preventDefault();
                  if (typedQuestion.trim()) submitQuestion({ text: typedQuestion.trim() });
                }}
              >
                <input
                  aria-label="Type a question"
                  placeholder="Where is the person sitting?"
                  value={typedQuestion}
                  onChange={(e) => setTypedQuestion(e.target.value)}
                />
                <button className="button" type="submit" disabled={isReasoning || isRecording || !typedQuestion.trim()}>Ask</button>
              </form>

              {reasoningError && <div className="notice" role="alert">{reasoningError}</div>}

              {reasoningResult && !isReasoning && (
                <div className="audio-player-container">
                  {!isPlaying && (
                    <h3 style={{ color: 'var(--text-secondary)', marginBottom: '1rem', fontWeight: 500 }}>
                      Your Answer is Ready
                    </h3>
                  )}

                  {reasoningResult.audio_url && <div
                    className={`chatgpt-play ${isPlaying ? 'audio-sphere' : ''}`}
                    onClick={!isPlaying ? togglePlay : undefined}
                  >
                    {!isPlaying ? (
                      <Play size={48} fill="currentColor" style={{ marginLeft: '8px' }} />
                    ) : (
                      <Sparkles size={48} color="white" />
                    )}
                  </div>}

                  {isPlaying && (
                    <div className="action-row">
                      <div className="action-btn" onClick={togglePlay}>
                        <div className="circle-btn">
                          <Pause size={24} fill="currentColor" />
                        </div>
                        <span>Hold</span>
                      </div>
                      <div className="action-btn" onClick={endPlayback}>
                        <div className="circle-btn danger">
                          <X size={28} />
                        </div>
                        <span>End</span>
                      </div>
                    </div>
                  )}

                  {!isPlaying && (
                    <div className="result-container" style={{ marginTop: '2rem' }}>
                      <div className="reasoning-box transcription">
                        <div className="reasoning-label">Your Question</div>
                        <div className="reasoning-text">&ldquo;{reasoningResult.transcription}&rdquo;</div>
                      </div>

                      <div className="reasoning-box">
                        <div className="reasoning-label">Neural Knowledge Answer</div>
                        <div className="reasoning-text" style={{ fontWeight: 600 }}>{reasoningResult.answer}</div>
                      </div>

                      <details className="reasoning-box evidence" open>
                        <summary className="reasoning-label">How was this answered?</summary>
                        <p>
                          {reasoningResult.method === "llm+cypher"
                            ? "Gemini wrote a graph query and phrased its result."
                            : "The built-in symbolic reasoner matched your question to the scene graph."}
                          {reasoningResult.note && ` (${reasoningResult.note})`}
                        </p>
                        {reasoningResult.facts.length > 0 && (
                          <ul>{reasoningResult.facts.map((f: any, i: number) => <li key={i}>{factText(f)}{f.inferred && " (commonsense)"}</li>)}</ul>
                        )}
                        {reasoningResult.cypher && <pre>{reasoningResult.cypher}</pre>}
                        {reasoningResult.records.length > 0 && <pre>{JSON.stringify(reasoningResult.records, null, 2)}</pre>}
                      </details>
                    </div>
                  )}
                </div>
              )}

            </div>
          )}
        </div>
      )}
    </div>
  );
}
