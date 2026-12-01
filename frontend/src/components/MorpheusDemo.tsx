import React, { useState, useEffect, useRef } from "react"
import {
  Camera,
  CameraOff,
  RefreshCw,
  Volume2,
  VolumeX,
  Upload,
  AlertTriangle,
  CheckCircle2,
  Activity,
  Cpu,
  Layers,
  FileText,
  BarChart3,
  Flame,
} from "lucide-react"

export interface MorpheusDemoProps {
  theme?: "light" | "dark"
}

const API_BASE = (import.meta.env.VITE_API_URL || "").replace(/\/+$/, "")

export default function MorpheusDemo({ theme = "dark" }: MorpheusDemoProps) {
  const isLight = theme === "light"
  const [activeTab, setActiveTab] = useState<"webcam" | "upload">("webcam")
  const [isCameraRunning, setIsCameraRunning] = useState(false)
  const [prediction, setPrediction] = useState("Standby")
  const [statusSub, setStatusSub] = useState("Camera is inactive. Click 'Start Camera' to begin.")
  const [isFatigued, setIsFatigued] = useState(false)
  const [engagedProb, setEngagedProb] = useState(0)
  const [fatiguedProb, setFatiguedProb] = useState(0)
  const [bufferLen, setBufferLen] = useState(0)
  const [audioAlert, setAudioAlert] = useState(true)
  const [fps, setFps] = useState(0)

  // Upload state
  const [uploading, setUploading] = useState(false)
  const [uploadProgress, setUploadProgress] = useState(0)
  const [uploadResult, setUploadResult] = useState<{
    duration_sec: number
    total_windows: number
    overall_decision: string
    fatigue_window_percentage: number
    timeline: Array<{ timestamp_sec: number; fatigue_probability: number; prediction: string }>
  } | null>(null)

  const videoRef = useRef<HTMLVideoElement>(null)
  const overlayRef = useRef<HTMLCanvasElement>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const timerRef = useRef<number | null>(null)
  const audioCtxRef = useRef<AudioContext | null>(null)
  const lastAlertTime = useRef(0)
  const prevTimeRef = useRef(0)
  const offCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const sessionId = useRef("session_" + Math.random().toString(36).substring(2, 9))
  const isProcessingRef = useRef(false)

  // Synthesize warning alarm using Web Audio API
  const triggerAudioAlarm = () => {
    if (!audioAlert) return
    const now = Date.now()
    if (now - lastAlertTime.current < 2500) return
    lastAlertTime.current = now

    try {
      if (!audioCtxRef.current) {
        audioCtxRef.current = new (window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext)()
      }
      const ctx = audioCtxRef.current
      const osc = ctx.createOscillator()
      const gain = ctx.createGain()
      osc.type = "sine"
      osc.frequency.setValueAtTime(587.33, ctx.currentTime) // D5
      osc.frequency.exponentialRampToValueAtTime(880, ctx.currentTime + 0.15) // A5
      gain.gain.setValueAtTime(0.25, ctx.currentTime)
      gain.gain.exponentialRampToValueAtTime(0.01, ctx.currentTime + 0.35)
      osc.connect(gain)
      gain.connect(ctx.destination)
      osc.start()
      osc.stop(ctx.currentTime + 0.35)
    } catch (e) {
      console.error("Audio error", e)
    }
  }

  const startCamera = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 15 } },
        audio: false,
      })
      streamRef.current = stream
      if (videoRef.current) {
        videoRef.current.srcObject = stream
        await videoRef.current.play()
      }
      setIsCameraRunning(true)
      prevTimeRef.current = 0
      setFps(0)
      setStatusSub("Collecting initial 16-frame temporal sequence...")

      // Set canvas dimensions
      if (overlayRef.current && videoRef.current) {
        overlayRef.current.width = videoRef.current.videoWidth || 640
        overlayRef.current.height = videoRef.current.videoHeight || 480
      }

      // Poll fast; isProcessingRef guarantees only 1 request is in-flight at a time
      timerRef.current = window.setInterval(captureAndInferFrame, 100)
    } catch (err: unknown) {
      console.error("Failed to access camera", err)
      alert("Unable to open camera: " + (err instanceof Error ? err.message : String(err)) + "\n\nTip: You can also use the 'Video File Analysis' tab to upload pre-recorded clips!")
    }
  }

  const stopCamera = () => {
    if (timerRef.current) {
      clearInterval(timerRef.current)
      timerRef.current = null
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop())
      streamRef.current = null
    }
    setIsCameraRunning(false)
    setPrediction("Standby")
    setStatusSub("Camera is inactive. Click 'Start Camera' to begin.")
    setIsFatigued(false)
    if (overlayRef.current) {
      const ctx = overlayRef.current.getContext("2d")
      ctx?.clearRect(0, 0, overlayRef.current.width, overlayRef.current.height)
    }
  }

  // Switch tabs — defined here (after stopCamera) to avoid forward reference
  const switchTab = (tab: "webcam" | "upload") => {
    setActiveTab(tab)
    if (tab === "upload") {
      stopCamera()
      setPrediction("Standby")
      setStatusSub("Upload a video file to begin analysis.")
      setEngagedProb(0)
      setFatiguedProb(0)
      setIsFatigued(false)
      setBufferLen(0)
    } else {
      setUploadResult(null)
      setPrediction("Standby")
      setStatusSub("Camera is inactive. Click 'Start Camera' to begin.")
      setEngagedProb(0)
      setFatiguedProb(0)
      setIsFatigued(false)
      setBufferLen(0)
    }
  }

  const resetBuffer = async () => {
    try {
      await fetch(`${API_BASE}/api/reset_session`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionId.current }),
      })
      setBufferLen(0)
      setEngagedProb(0)
      setFatiguedProb(0)
      setPrediction("Ready")
      setStatusSub("Temporal sequence buffer reset.")
      setIsFatigued(false)
    } catch (e) {
      console.error(e)
    }
  }

  const captureAndInferFrame = async () => {
    const video = videoRef.current
    if (!video || !video.videoWidth) return
    if (isProcessingRef.current) return
    isProcessingRef.current = true

    // Calculate real-time FPS
    const now = performance.now()
    if (prevTimeRef.current > 0) {
      const delta = now - prevTimeRef.current
      if (delta > 0) {
        const inst = 1000 / delta
        setFps((prev) => (prev === 0 ? Math.round(inst) : Math.round(prev * 0.7 + inst * 0.3)))
      }
    }
    prevTimeRef.current = now

    const vw = video.videoWidth || 320
    const vh = video.videoHeight || 240
    const camScale = Math.min(1, 260 / Math.max(vw, vh))
    const cw = Math.max(120, Math.round(vw * camScale))
    const ch = Math.max(90, Math.round(vh * camScale))

    if (!offCanvasRef.current) {
      offCanvasRef.current = document.createElement("canvas")
    }
    const offCanvas = offCanvasRef.current
    if (offCanvas.width !== cw || offCanvas.height !== ch) {
      offCanvas.width = cw
      offCanvas.height = ch
    }
    const offCtx = offCanvas.getContext("2d")
    if (!offCtx) {
      isProcessingRef.current = false
      return
    }
    offCtx.drawImage(video, 0, 0, cw, ch)
    const b64 = offCanvas.toDataURL("image/jpeg", 0.65)

    try {
      const res = await fetch(`${API_BASE}/api/process_frame`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionId.current, image_base64: b64 }),
      })
      const data = await res.json()

      // Update Buffer & Stats
      const len = data.buffer_len || 0
      setBufferLen(len)

      // Draw bounding box
      const canvas = overlayRef.current
      if (canvas) {
        const ctx = canvas.getContext("2d")
        if (ctx) {
          ctx.clearRect(0, 0, canvas.width, canvas.height)
          if (data.face_box) {
            const [fx, fy, fw, fh] = data.face_box
            const scaleX = canvas.width / cw
            const scaleY = canvas.height / ch
            // video is mirrored via CSS scaleX(-1), mirror coordinates on canvas
            const drawX = (cw - (fx + fw)) * scaleX
            const drawY = fy * scaleY
            const drawW = fw * scaleX
            const drawH = fh * scaleY

            ctx.strokeStyle = data.is_fatigued ? "#ef4444" : "#10b981"
            ctx.lineWidth = 3
            ctx.strokeRect(drawX, drawY, drawW, drawH)

            // Label pill
            ctx.fillStyle = data.is_fatigued ? "rgba(239, 68, 68, 0.9)" : "rgba(16, 185, 129, 0.9)"
            ctx.fillRect(drawX, Math.max(0, drawY - 24), 110, 22)
            ctx.fillStyle = "#ffffff"
            ctx.font = "600 12px sans-serif"
            ctx.fillText(data.prediction, drawX + 8, Math.max(16, drawY - 8))
          }
        }
      }

      if (data.status === "buffering") {
        setPrediction("Buffering...")
        setStatusSub(`Collecting temporal window (${len}/16 frames)`)
        setIsFatigued(false)
        return
      }

      // Ready
      const pEng = (data.probabilities?.Engaged || 0) * 100
      const pFat = (data.probabilities?.Fatigued || 0) * 100
      setEngagedProb(pEng)
      setFatiguedProb(pFat)
      setPrediction(data.prediction)
      setIsFatigued(data.is_fatigued)

      if (data.is_fatigued) {
        setStatusSub("Prolonged micro-movement slowdown / blink drift detected!")
        triggerAudioAlarm()
      } else {
        setStatusSub("Normal vigilance and responsive facial micro-dynamics.")
      }
    } catch (e) {
      console.error("Frame inference error", e)
    } finally {
      isProcessingRef.current = false
    }
  }

  const extractVideoWindowsInBrowser = async (
    file: File
  ): Promise<{
    durationSec: number
    windows: Array<{ timestampSec: number; frames: string[] }>
  }> => {
    const objectUrl = URL.createObjectURL(file)
    const video = document.createElement("video")
    video.muted = true
    video.playsInline = true
    video.preload = "auto"
    video.src = objectUrl

    try {
      await new Promise<void>((resolve, reject) => {
        const timer = window.setTimeout(() => reject(new Error("Video metadata load timed out")), 8000)
        video.onloadedmetadata = () => {
          window.clearTimeout(timer)
          resolve()
        }
        video.onerror = () => {
          window.clearTimeout(timer)
          reject(new Error("Browser cannot decode this video format"))
        }
      })

      const duration = video.duration
      if (!Number.isFinite(duration) || duration <= 0.1) {
        throw new Error("Video has invalid duration")
      }

      // Preserve exact video aspect ratio (never squash portrait/widescreen faces)
      const vw = video.videoWidth || 320
      const vh = video.videoHeight || 240
      const scale = Math.min(1, 320 / Math.max(vw, vh))
      const cw = Math.max(120, Math.round(vw * scale))
      const ch = Math.max(90, Math.round(vh * scale))

      const canvas = document.createElement("canvas")
      canvas.width = cw
      canvas.height = ch
      const ctx = canvas.getContext("2d")
      if (!ctx) throw new Error("Canvas context unavailable")

      // Sample real consecutive temporal windows (0.5s apart) evenly across the video
      const windowSpan = Math.min(3.0, Math.max(0.8, duration * 0.8))
      const framesPerWindow = 5
      const numWindows = duration <= 5 ? 1 : Math.min(6, Math.max(2, Math.floor(duration / 8) + 1))
      const safeMaxStart = Math.max(0.05, duration - windowSpan - 0.05)

      const windows: Array<{ timestampSec: number; frames: string[] }> = []
      for (let w = 0; w < numWindows; w++) {
        const startT = numWindows === 1 ? 0.05 : (w / (numWindows - 1)) * safeMaxStart
        const winFrames: string[] = []
        for (let f = 0; f < framesPerWindow; f++) {
          const t = Math.min(
            duration - 0.05,
            startT + (f / Math.max(framesPerWindow - 1, 1)) * windowSpan
          )
          await new Promise<void>((resolve) => {
            const seekTimer = window.setTimeout(resolve, 2500)
            video.onseeked = () => {
              window.clearTimeout(seekTimer)
              resolve()
            }
            video.currentTime = t
          })
          ctx.drawImage(video, 0, 0, cw, ch)
          winFrames.push(canvas.toDataURL("image/jpeg", 0.65))
        }
        windows.push({
          timestampSec: Math.round((startT + windowSpan / 2) * 10) / 10,
          frames: winFrames,
        })
      }

      return { durationSec: Math.round(duration * 10) / 10, windows }
    } finally {
      video.removeAttribute("src")
      video.load()
      URL.revokeObjectURL(objectUrl)
    }
  }

  // Handle Video File Upload (decodes temporal windows in browser to avoid backend OOM/timeouts)
  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file) return

    setUploading(true)
    setUploadProgress(5)
    setUploadResult(null)
    setBufferLen(0)

    try {
      if (API_BASE) {
        setStatusSub("Connecting to inference backend (cold starts can take ~45s)...")
        await fetch(`${API_BASE}/health`).catch(() => {})
      }

      let data: {
        duration_sec: number
        total_windows: number
        overall_decision: string
        fatigue_window_percentage: number
        timeline: Array<{ timestamp_sec: number; fatigue_probability: number; prediction: string }>
        error?: string
      } | null = null

      try {
        setStatusSub("Sampling temporal windows locally...")
        const { durationSec, windows } = await extractVideoWindowsInBrowser(file)
        const totalFrames = windows.reduce((sum, w) => sum + w.frames.length, 0)
        let doneFrames = 0

        const rawTimeline: Array<{
          timestamp_sec: number
          fatigue_probability: number
          prediction: string
          has_face: boolean
        }> = []

        for (let wIdx = 0; wIdx < windows.length; wIdx++) {
          const win = windows[wIdx]
          const winSession = `vid_${wIdx}_` + Math.random().toString(36).substring(2, 8)
          const readyProbs: number[] = []
          let winHasFace = false

          try {
            for (let fIdx = 0; fIdx < win.frames.length; fIdx++) {
              doneFrames += 1
              setStatusSub(`Analyzing window ${wIdx + 1}/${windows.length} (frame ${doneFrames}/${totalFrames})...`)
              setUploadProgress(Math.round((doneFrames / totalFrames) * 100))
              setBufferLen(Math.min(16, Math.round((doneFrames / totalFrames) * 16)))

              const res = await fetch(`${API_BASE}/api/process_frame`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                  session_id: winSession,
                  image_base64: win.frames[fIdx],
                }),
              })
              if (!res.ok) {
                throw new Error(`Backend returned HTTP ${res.status}`)
              }
              const frameRes = await res.json()
              if (frameRes.face_box) winHasFace = true
              if (frameRes.status === "ready") {
                readyProbs.push(Number(frameRes.probabilities?.Fatigued ?? 0.5))
              }
            }
          } finally {
            fetch(`${API_BASE}/api/reset_session`, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ session_id: winSession }),
            }).catch(() => {})
          }

          if (readyProbs.length > 0) {
            const avgProb = readyProbs.reduce((a, b) => a + b, 0) / readyProbs.length
            const rounded = Math.round(avgProb * 1000) / 1000
            rawTimeline.push({
              timestamp_sec: win.timestampSec,
              fatigue_probability: rounded,
              prediction: rounded >= 0.5 ? "Fatigued" : "Engaged",
              has_face: winHasFace,
            })
          }
        }

        const anyFace = rawTimeline.some((r) => r.has_face)
        if (!rawTimeline.length || !anyFace) {
          throw new Error("No face detected in any sampled window. Please upload a video with a visible face.")
        }

        const timeline = rawTimeline.map((item) => ({
          timestamp_sec: item.timestamp_sec,
          fatigue_probability: item.fatigue_probability,
          prediction: item.prediction,
        }))

        const fatigueVotes = timeline.filter((t) => t.prediction === "Fatigued").length
        const fatiguePct = Math.round((fatigueVotes / timeline.length) * 1000) / 10
        data = {
          duration_sec: durationSec,
          total_windows: timeline.length,
          overall_decision: fatigueVotes >= timeline.length / 2 ? "Fatigued" : "Engaged",
          fatigue_window_percentage: fatiguePct,
          timeline,
        }
      } catch (browserErr: unknown) {
        const msg = browserErr instanceof Error ? browserErr.message : String(browserErr)
        if (!msg.includes("decode") && !msg.includes("timed out") && !msg.includes("invalid duration")) {
          throw browserErr
        }

        setStatusSub("Uploading video for server-side decoding...")
        const formData = new FormData()
        formData.append("file", file)
        const res = await fetch(`${API_BASE}/api/analyze_video`, {
          method: "POST",
          body: formData,
        })
        const contentType = res.headers.get("content-type") || ""
        if (!contentType.includes("application/json")) {
          const text = await res.text()
          throw new Error(`Server returned ${res.status}: ${text.slice(0, 140)}`)
        }
        data = await res.json()
        if (!res.ok || data?.error) {
          throw new Error(data?.error || `HTTP ${res.status}`)
        }
      }

      if (!data) {
        throw new Error("Empty analysis result")
      }

      setUploadResult(data)
      const isVideoFatigued = data.overall_decision === "Fatigued"
      const pFat = data.fatigue_window_percentage
      const pEng = 100 - pFat
      setIsFatigued(isVideoFatigued)
      setPrediction(data.overall_decision)
      setEngagedProb(pEng)
      setFatiguedProb(pFat)
      setBufferLen(16)
      setStatusSub(
        isVideoFatigued
          ? `Fatigue detected in ${pFat.toFixed(1)}% of sampled windows across this session.`
          : `Subject appears alert across ${pEng.toFixed(1)}% of sampled windows.`
      )
    } catch (err: unknown) {
      console.error(err)
      alert("Analysis failed: " + (err instanceof Error ? err.message : String(err)))
    } finally {
      setUploading(false)
      setUploadProgress(0)
      e.target.value = ""
    }
  }

  useEffect(() => {
    return () => {
      stopCamera()
    }
  }, [])

  const cardBg = isLight
    ? "bg-white/85 backdrop-blur-xl border border-black/10 shadow-xl"
    : "bg-slate-900/70 backdrop-blur-xl border border-white/10 shadow-2xl"
  const textTitle = isLight ? "text-slate-900" : "text-white"
  const textSub = isLight ? "text-slate-600" : "text-slate-400"
  const textMuted = isLight ? "text-slate-500" : "text-slate-400"
  const borderSubtle = isLight ? "border-black/5" : "border-white/5"
  const trackBg = isLight ? "bg-slate-200/80 border-slate-300" : "bg-slate-800 border-white/5"
  const badgeStyle = isLight
    ? "bg-indigo-100/90 border-indigo-200 text-indigo-800"
    : "bg-indigo-500/10 border-indigo-500/30 text-indigo-300"
  const boxBg = isLight ? "bg-slate-100 border-black/5" : "bg-white/[0.03] border-white/5"

  return (
    <div className="w-full max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-16">
      {/* Section Header */}
      <div className="text-center mb-12">
        <div className={`inline-flex items-center gap-2 px-3 py-1.5 rounded-full ${badgeStyle} text-xs font-semibold uppercase tracking-wider mb-4`}>
          <Activity className="w-4 h-4 text-indigo-400" />
          Interactive Evaluation Lab
        </div>
        <h2 className={`text-3xl sm:text-5xl font-extrabold tracking-tight ${textTitle} mb-4`}>
          Live Fatigue & Engagement Inference
        </h2>
        <p className={`max-w-2xl mx-auto ${textSub} text-base sm:text-lg`}>
          Evaluate Morpheus in real time using your webcam or analyze an existing video session. The model extracts 16-frame spatiotemporal sequences to classify vigilance states.
        </p>

        {/* Tab Controls */}
        <div className="flex justify-center gap-3 mt-8">
          <button
            onClick={() => switchTab("webcam")}
            className={`inline-flex items-center gap-2 px-5 py-2.5 rounded-xl font-medium text-sm transition-all cursor-pointer ${
              activeTab === "webcam"
                ? "bg-indigo-600 text-white shadow-lg shadow-indigo-600/30 border border-indigo-400/40"
                : isLight
                ? "bg-white/80 text-slate-700 hover:text-slate-900 border border-black/10 shadow-sm"
                : "bg-slate-800/60 text-slate-400 hover:text-white border border-white/5"
            }`}
          >
            <Camera className="w-4 h-4" />
            Live Webcam Feed
          </button>
          <button
            onClick={() => switchTab("upload")}
            className={`inline-flex items-center gap-2 px-5 py-2.5 rounded-xl font-medium text-sm transition-all cursor-pointer ${
              activeTab === "upload"
                ? "bg-indigo-600 text-white shadow-lg shadow-indigo-600/30 border border-indigo-400/40"
                : isLight
                ? "bg-white/80 text-slate-700 hover:text-slate-900 border border-black/10 shadow-sm"
                : "bg-slate-800/60 text-slate-400 hover:text-white border border-white/5"
            }`}
          >
            <Upload className="w-4 h-4" />
            Video File Analysis
          </button>
        </div>
      </div>

      {/* Main Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
        {/* Left Column: Viewport (7 Cols) */}
        <div className={`lg:col-span-7 ${cardBg} rounded-2xl p-6 relative overflow-hidden`}>
          {activeTab === "webcam" ? (
            <div>
              {/* Video Display Viewport */}
              <div className="relative w-full h-[420px] bg-black rounded-xl overflow-hidden flex items-center justify-center border border-white/5 shadow-inner">
                <video
                  ref={videoRef}
                  autoPlay
                  playsInline
                  muted
                  className="w-full h-full object-cover -scale-x-100"
                />
                <canvas
                  ref={overlayRef}
                  className="absolute inset-0 w-full h-full pointer-events-none"
                />

                {!isCameraRunning && (
                  <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 text-slate-500 bg-slate-950/80 p-6 text-center">
                    <Camera className="w-14 h-14 stroke-1 opacity-40 text-indigo-400" />
                    <p className="text-sm font-medium text-slate-400">
                      Camera is currently turned off. Click "Start Camera" to initialize the live feed.
                    </p>
                  </div>
                )}

                {/* Floating Top HUD Status Bar */}
                {isCameraRunning && (
                  <div className="absolute top-3 left-3 right-3 flex justify-between items-center bg-slate-950/70 backdrop-blur-md px-3.5 py-1.5 rounded-lg border border-white/10 text-xs">
                    <span className="font-mono text-indigo-300 flex items-center gap-1.5">
                      <span className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse"></span>
                      MORPHEUS RUNTIME | {fps} FPS
                    </span>
                    <span className="font-mono text-slate-400">
                      BUFFER: {bufferLen}/16
                    </span>
                  </div>
                )}
              </div>

              {/* Action Toolbar */}
              <div className="flex flex-wrap items-center justify-between gap-4 mt-6">
                <div className="flex items-center gap-3">
                  {!isCameraRunning ? (
                    <button
                      onClick={startCamera}
                      className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl font-semibold text-sm bg-gradient-to-r from-indigo-500 via-purple-500 to-pink-500 text-white shadow-lg shadow-indigo-500/25 hover:shadow-indigo-500/40 hover:-translate-y-0.5 transition-all cursor-pointer"
                    >
                      <Camera className="w-4 h-4" />
                      Start Camera
                    </button>
                  ) : (
                    <button
                      onClick={stopCamera}
                      className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl font-semibold text-sm bg-red-600 hover:bg-red-700 text-white shadow-lg shadow-red-600/25 transition-all cursor-pointer"
                    >
                      <CameraOff className="w-4 h-4" />
                      Stop Camera
                    </button>
                  )}

                  <button
                    onClick={resetBuffer}
                    disabled={!isCameraRunning}
                    className={`inline-flex items-center gap-1.5 px-4 py-2.5 rounded-xl text-xs font-semibold ${
                      isLight
                        ? "bg-black/5 hover:bg-black/10 text-slate-700 border border-black/10"
                        : "bg-white/5 hover:bg-white/10 text-slate-300 border border-white/10"
                    } transition-all cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed`}
                  >
                    <RefreshCw className="w-3.5 h-3.5" />
                    Reset Buffer
                  </button>
                </div>

                <label className={`flex items-center gap-2 text-xs font-medium ${isLight ? "text-slate-700" : "text-slate-300"} cursor-pointer select-none`}>
                  <input
                    type="checkbox"
                    checked={audioAlert}
                    onChange={(e) => setAudioAlert(e.target.checked)}
                    className="rounded bg-slate-800 border-white/20 text-indigo-500 focus:ring-0 cursor-pointer"
                  />
                  {audioAlert ? (
                    <Volume2 className="w-4 h-4 text-indigo-400" />
                  ) : (
                    <VolumeX className="w-4 h-4 text-slate-500" />
                  )}
                  <span>Audible Alarm on Fatigue</span>
                </label>
              </div>
            </div>
          ) : (
            /* Video Upload View */
            <div className="flex flex-col items-center justify-center p-6 text-center">
              <label
                htmlFor="videoFileInput"
                className={`w-full border-2 border-dashed ${
                  isLight
                    ? "border-slate-300 hover:border-indigo-500 bg-slate-50/60"
                    : "border-white/15 hover:border-indigo-500/60 bg-white/[0.02]"
                } rounded-xl p-10 cursor-pointer hover:bg-indigo-500/[0.04] transition-all flex flex-col items-center justify-center group`}
              >
                <div className="w-14 h-14 rounded-2xl bg-indigo-500/10 flex items-center justify-center mb-4 group-hover:scale-110 transition-transform">
                  <Upload className="w-7 h-7 text-indigo-400" />
                </div>
                <h3 className={`text-base font-semibold ${textTitle} mb-1`}>
                  Upload Video File (.mp4, .mov, .avi)
                </h3>
                <p className={`text-xs ${textSub} max-w-sm mb-4`}>
                  Drag and drop a recording or click to browse. Morpheus will sample 16-frame spatiotemporal windows across the session.
                </p>
                <span className={`px-3 py-1.5 rounded-lg ${
                  isLight
                    ? "bg-slate-200 text-slate-700 border border-slate-300"
                    : "bg-white/5 border border-white/10 text-indigo-300"
                } text-xs font-medium`}>
                  Select Video File
                </span>
                <input
                  id="videoFileInput"
                  type="file"
                  accept="video/*"
                  onChange={handleFileUpload}
                  className="hidden"
                />
              </label>

              {uploading && (
                <div className="w-full mt-6 text-left">
                  <div className="flex items-center justify-between text-xs text-indigo-400 font-mono mb-2">
                    <span>{statusSub}</span>
                    <span>{uploadProgress}%</span>
                  </div>
                  <div className="w-full h-2 bg-white/10 rounded-full overflow-hidden">
                    <div
                      className="h-full bg-gradient-to-r from-indigo-500 to-pink-500 transition-all duration-300 rounded-full"
                      style={{ width: `${Math.max(8, uploadProgress)}%` }}
                    ></div>
                  </div>
                </div>
              )}

              {uploadResult && (
                <div className="w-full mt-6 text-left border-t border-white/10 pt-6">
                  <div className="flex justify-between items-center mb-4">
                    <h4 className="text-sm font-semibold text-white flex items-center gap-2">
                      <BarChart3 className="w-4 h-4 text-indigo-400" />
                      Session Drift Timeline
                    </h4>
                    <span
                      className={`text-xs px-2.5 py-1 rounded-full font-bold uppercase ${
                        uploadResult.overall_decision === "Fatigued"
                          ? "bg-red-500/20 text-red-400 border border-red-500/30"
                          : "bg-emerald-500/20 text-emerald-400 border border-emerald-500/30"
                      }`}
                    >
                      Overall: {uploadResult.overall_decision} ({uploadResult.fatigue_window_percentage}% Drowsy)
                    </span>
                  </div>

                  <div className="max-h-60 overflow-y-auto space-y-2 pr-1 text-xs">
                    {uploadResult.timeline.map((win, idx) => {
                      const noFace = win.prediction === "No face"
                      const isFat = win.prediction === "Fatigued"
                      return (
                        <div
                          key={idx}
                          className={`flex justify-between items-center p-2.5 rounded-lg border font-mono ${
                            noFace
                              ? "bg-white/[0.01] border-white/5 opacity-50"
                              : "bg-white/[0.03] border-white/5"
                          }`}
                        >
                          <span className={noFace ? "text-slate-500" : "text-slate-300"}>
                            Window #{idx + 1} (T = {win.timestamp_sec}s)
                          </span>
                          <div className="flex items-center gap-2">
                            <span
                              className={
                                noFace
                                  ? "text-slate-500 font-medium"
                                  : isFat
                                  ? "text-red-400 font-bold"
                                  : "text-emerald-400 font-bold"
                              }
                            >
                              {noFace ? "— No face" : win.prediction}
                            </span>
                            {!noFace && (
                              <span className="text-slate-500">
                                ({(win.fatigue_probability! * 100).toFixed(1)}%)
                              </span>
                            )}
                          </div>
                        </div>
                      )
                    })}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Right Column: Status & Statistics (5 Cols) */}
        <div className="lg:col-span-5 flex flex-col gap-6">
          {/* Main State Card */}
          <div
            className={`${cardBg} rounded-2xl p-6 transition-all duration-300 ${
              isFatigued
                ? "border-red-500/50 shadow-red-500/10 bg-red-950/20"
                : prediction === "Engaged"
                ? "border-emerald-500/40 shadow-emerald-500/10 bg-emerald-950/20"
                : ""
            }`}
          >
            <div className="flex justify-between items-center mb-3">
              <span className={`text-xs font-bold uppercase tracking-wider ${textMuted}`}>
                Cognitive State Estimation
              </span>
              {isFatigued && (
                <span className="flex items-center gap-1 text-[11px] font-bold text-red-400 bg-red-500/20 border border-red-500/30 px-2 py-0.5 rounded-full uppercase animate-pulse">
                  <AlertTriangle className="w-3 h-3" />
                  Alert Active
                </span>
              )}
            </div>

            <div className="text-center py-4">
              <div
                className={`text-4xl sm:text-5xl font-black tracking-tight ${
                  isFatigued
                    ? "text-red-400 drop-shadow-[0_0_20px_rgba(239,68,68,0.4)]"
                    : prediction === "Engaged"
                    ? "text-emerald-400 drop-shadow-[0_0_20px_rgba(16,185,129,0.3)]"
                    : isLight
                    ? "text-slate-900"
                    : "text-slate-200"
                }`}
              >
                {prediction}
              </div>
              <p className={`text-xs ${textSub} mt-2 max-w-sm mx-auto`}>{statusSub}</p>
            </div>

            {/* Probability Breakdown */}
            <div className={`space-y-4 pt-4 border-t ${borderSubtle}`}>
              <div>
                <div className={`flex justify-between text-xs font-semibold ${isLight ? "text-slate-700" : "text-slate-300"} mb-1.5`}>
                  <span className="flex items-center gap-1.5">
                    <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
                    Engaged (Alert)
                  </span>
                  <span className="font-mono text-emerald-500 font-bold">{engagedProb.toFixed(1)}%</span>
                </div>
                <div className={`w-full h-2.5 ${trackBg} rounded-full overflow-hidden p-0.5`}>
                  <div
                    className="h-full bg-gradient-to-r from-emerald-500 to-teal-400 rounded-full transition-all duration-300"
                    style={{ width: `${engagedProb}%` }}
                  />
                </div>
              </div>

              <div>
                <div className={`flex justify-between text-xs font-semibold ${isLight ? "text-slate-700" : "text-slate-300"} mb-1.5`}>
                  <span className="flex items-center gap-1.5">
                    <Flame className="w-3.5 h-3.5 text-red-400" />
                    Fatigued (Drowsy)
                  </span>
                  <span className="font-mono text-red-500 font-bold">{fatiguedProb.toFixed(1)}%</span>
                </div>
                <div className={`w-full h-2.5 ${trackBg} rounded-full overflow-hidden p-0.5`}>
                  <div
                    className="h-full bg-gradient-to-r from-red-500 to-orange-500 rounded-full transition-all duration-300"
                    style={{ width: `${fatiguedProb}%` }}
                  />
                </div>
              </div>
            </div>
          </div>

          {/* Temporal Buffer / Window Count Visualizer */}
          <div className={`${cardBg} rounded-2xl p-5`}>
            <div className="flex justify-between items-center mb-3">
              <span className={`text-xs font-bold uppercase tracking-wider ${textMuted} flex items-center gap-1.5`}>
                <Layers className="w-3.5 h-3.5 text-indigo-400" />
                {activeTab === "upload" ? "Analysis Windows" : "Temporal Window Queue (T = 16)"}
              </span>
              {activeTab === "upload" && uploadResult ? (
                <span className="font-mono text-xs text-indigo-400 font-semibold">{uploadResult.total_windows} Windows Analysed</span>
              ) : (
                <span className="font-mono text-xs text-indigo-400 font-semibold">{bufferLen} / 16 Frames</span>
              )}
            </div>

            {activeTab === "upload" && uploadResult ? (
              <div className="grid grid-cols-8 sm:grid-cols-16 gap-1.5 py-1">
                {Array.from({ length: 16 }).map((_, i) => {
                  const winIdx = Math.floor(i * uploadResult.timeline.length / 16)
                  const win = uploadResult.timeline[Math.min(winIdx, uploadResult.timeline.length - 1)]
                  const noFace = win?.prediction === "No face"
                  const fat = win?.prediction === "Fatigued"
                  return (
                    <div
                      key={i}
                      title={
                        noFace
                          ? `T=${win.timestamp_sec}s: No face detected`
                          : win ? `T=${win.timestamp_sec}s: ${win.prediction} (${((win.fatigue_probability ?? 0)*100).toFixed(1)}%)` : ""
                      }
                      className={`h-4 rounded transition-all duration-200 ${
                        noFace
                          ? "bg-slate-600/40 border border-slate-600/30"
                          : fat
                          ? "bg-red-500 shadow-[0_0_8px_rgba(239,68,68,0.5)]"
                          : "bg-emerald-500 shadow-[0_0_8px_rgba(16,185,129,0.4)]"
                      }`}
                    />
                  )
                })}
              </div>
            ) : (
              <div className="grid grid-cols-8 sm:grid-cols-16 gap-1.5 py-1">
                {Array.from({ length: 16 }).map((_, i) => (
                  <div
                    key={i}
                    className={`h-4 rounded transition-all duration-200 ${
                      i < bufferLen
                        ? "bg-indigo-500 shadow-[0_0_8px_rgba(99,102,241,0.6)]"
                        : isLight
                        ? "bg-slate-200"
                        : "bg-white/5"
                    }`}
                  />
                ))}
              </div>
            )}
            <p className={`text-[11px] ${textMuted} mt-2`}>
              {activeTab === "upload"
                ? "Red = Fatigued window · Green = Engaged window. Hover for per-window timestamp and score."
                : "The model ingests 16 consecutive face-cropped representations into a 2-layer LSTM to detect temporal drift patterns."}
            </p>
          </div>

          {/* Model Specs Card */}
          <div className={`${cardBg} rounded-2xl p-5`}>
            <div className={`text-xs font-bold uppercase tracking-wider ${textMuted} mb-3 flex items-center gap-1.5`}>
              <Cpu className="w-3.5 h-3.5 text-indigo-400" />
              Trained Model Architecture
            </div>

            <div className="grid grid-cols-2 gap-2 text-xs">
              <div className={`${boxBg} p-2.5 rounded-xl`}>
                <span className={`${textMuted} text-[10px] block uppercase`}>Backbone</span>
                <span className={`font-mono ${isLight ? "text-slate-900" : "text-slate-200"} font-semibold`}>MobileNetV2 (1280-D)</span>
              </div>
              <div className={`${boxBg} p-2.5 rounded-xl`}>
                <span className={`${textMuted} text-[10px] block uppercase`}>Temporal Model</span>
                <span className={`font-mono ${isLight ? "text-slate-900" : "text-slate-200"} font-semibold`}>Stacked LSTM (h=256)</span>
              </div>
              <div className={`${boxBg} p-2.5 rounded-xl`}>
                <span className={`${textMuted} text-[10px] block uppercase`}>Test Macro-F1</span>
                <span className="font-mono text-indigo-400 font-semibold">0.733 (Held-Out)</span>
              </div>
              <div className={`${boxBg} p-2.5 rounded-xl`}>
                <span className={`${textMuted} text-[10px] block uppercase`}>Fatigue Recall</span>
                <span className="font-mono text-emerald-500 font-semibold">84.6% (Safety-Critical)</span>
              </div>
            </div>

            <div className={`mt-4 pt-3 border-t ${borderSubtle} flex justify-between items-center text-xs`}>
              <span className={textMuted}>Trained on UTA-RLDD (Kaggle)</span>
              <a
                href="/Morpheus_Paper.pdf"
                target="_blank"
                rel="noreferrer"
                className="text-indigo-400 hover:text-indigo-300 inline-flex items-center gap-1 font-semibold"
              >
                <FileText className="w-3.5 h-3.5" />
                View Paper
              </a>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
