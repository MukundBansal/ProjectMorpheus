import React from "react"
import SculptureHero from "@/components/ui/liquid-sculpture-hero"
import MorpheusDemo from "@/components/MorpheusDemo"
import {
  Layers,
  Cpu,
  Flame,
  Activity,
  FileText,
  CheckCircle2,
  Clock,
  ShieldAlert,
  ArrowUpRight,
  ChevronDown,
} from "lucide-react"

function GithubIcon({ className = "w-4 h-4" }: { className?: string }) {
  return (
    <svg className={className} fill="currentColor" viewBox="0 0 24 24" aria-hidden="true">
      <path
        fillRule="evenodd"
        d="M12 2C6.477 2 2 6.484 2 12.017c0 4.425 2.865 8.18 6.839 9.504.5.092.682-.217.682-.483 0-.237-.008-.868-.013-1.703-2.782.605-3.369-1.343-3.369-1.343-.454-1.158-1.11-1.466-1.11-1.466-.908-.62.069-.608.069-.608 1.003.07 1.53 1.032 1.53 1.032.892 1.53 2.341 1.088 2.91.832.092-.647.35-1.088.636-1.338-2.22-.253-4.555-1.113-4.555-4.951 0-1.093.39-1.988 1.029-2.688-.103-.253-.446-1.272.098-2.65 0 0 .84-.27 2.75 1.026A9.564 9.564 0 0112 6.844c.85.004 1.705.115 2.504.337 1.909-1.296 2.747-1.027 2.747-1.027.546 1.379.202 2.398.1 2.651.64.7 1.028 1.595 1.028 2.688 0 3.848-2.339 4.695-4.566 4.943.359.309.678.92.678 1.855 0 1.338-.012 2.419-.012 2.747 0 .268.18.58.688.482A10.019 10.019 0 0022 12.017C22 6.484 17.522 2 12 2z"
        clipRule="evenodd"
      />
    </svg>
  )
}

export default function App() {
  return (
    <div className="w-full min-h-screen bg-[#07090e] text-slate-100 selection:bg-indigo-500/30 selection:text-indigo-200">
      {/* ── 1. Hero with WebGL2 Liquid Sculpture ── */}
      <SculptureHero
        brand="Morpheus®"
        backdropText="morpheus"
        eyebrow="Temporal Recurrent-Convolutional AI · MobileNetV2 + LSTM"
        headline={"Vision that\nnever blinks."}
        headlineAccent="never blinks."
        body="A state-of-the-art multimodal framework for real-time human fatigue and engagement estimation in video streams. Combining MobileNetV2 spatial feature extraction with a 2-layer LSTM temporal network, trained on UTA-RLDD with Focal Loss (84.6% fatigue recall, 75.0% video-level accuracy)."
        primaryCta={{ label: "Launch Live Demo ↓", href: "#demo" }}
        secondaryCta={{ label: "Read Research Paper", href: "/Morpheus_Paper.pdf" }}
        navLinks={[
          { label: "Live Demo", href: "#demo" },
          { label: "Architecture", href: "#architecture" },
          { label: "Benchmarks", href: "#benchmarks" },
          { label: "Research Paper", href: "/Morpheus_Paper.pdf" },
        ]}
        navCta={{ label: "GitHub", href: "https://github.com/MukundBansal/ProjectMorpheus" }}
        theme="dark"
        darkBackground="#07090e"
        hint="Move across the neural particle form"
        hintTouch="Touch the neural form"
        showCredit={false}
      />

      {/* ── 2. Live Demo Area (Smooth Scroll Anchor) ── */}
      <section
        id="demo"
        className="relative z-10 pt-12 pb-20 px-4 sm:px-6 lg:px-8 border-t border-white/[0.08] bg-gradient-to-b from-[#07090e] via-[#090b12] to-[#07090e]"
      >
        <MorpheusDemo />
      </section>

      {/* ── 3. Architecture Deep-Dive ── */}
      <section
        id="architecture"
        className="relative z-10 py-24 px-4 sm:px-6 lg:px-8 border-t border-white/[0.08] bg-[#07090e]"
      >
        <div className="max-w-6xl mx-auto">
          <div className="text-center max-w-3xl mx-auto mb-16">
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full text-xs font-semibold tracking-wide bg-emerald-500/10 text-emerald-400 border border-emerald-500/20 mb-4">
              <Layers className="w-3.5 h-3.5" />
              End-to-End Pipeline
            </div>
            <h2 className="text-3xl sm:text-4xl font-extrabold tracking-tight text-white mb-4">
              Temporal Recurrent-Convolutional Architecture
            </h2>
            <p className="text-slate-400 text-sm sm:text-base">
              Single-frame classifiers fail on subtle fatigue signs like microsleeps or slow head nodding.
              Morpheus captures micro-temporal dynamics across a sliding 16-frame window.
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-8">
            {/* Card 1: Spatial */}
            <div className="bg-slate-900/40 border border-white/10 rounded-2xl p-7 hover:border-indigo-500/40 transition-all duration-300 relative group">
              <div className="w-12 h-12 rounded-xl bg-indigo-500/10 border border-indigo-500/20 flex items-center justify-center text-indigo-400 mb-6 group-hover:scale-110 transition-transform">
                <Cpu className="w-6 h-6" />
              </div>
              <div className="text-xs font-mono text-indigo-400 uppercase tracking-wider mb-2">Stage 01</div>
              <h3 className="text-xl font-bold text-white mb-3">Spatial Feature Extraction</h3>
              <p className="text-slate-400 text-sm leading-relaxed mb-4">
                MobileNetV2 backbone pre-trained on ImageNet with inverted residual blocks. Crops and transforms each
                facial region into a compact 1280-dimensional feature embedding at minimal edge compute.
              </p>
              <ul className="text-xs text-slate-400 space-y-1.5 font-mono">
                <li className="flex items-center gap-2">
                  <span className="w-1.5 h-1.5 rounded-full bg-indigo-400" /> Input: 3 × 224 × 224 face crops
                </li>
                <li className="flex items-center gap-2">
                  <span className="w-1.5 h-1.5 rounded-full bg-indigo-400" /> Output: 1280-D spatial vector
                </li>
              </ul>
            </div>

            {/* Card 2: Temporal */}
            <div className="bg-slate-900/40 border border-white/10 rounded-2xl p-7 hover:border-purple-500/40 transition-all duration-300 relative group">
              <div className="w-12 h-12 rounded-xl bg-purple-500/10 border border-purple-500/20 flex items-center justify-center text-purple-400 mb-6 group-hover:scale-110 transition-transform">
                <Clock className="w-6 h-6" />
              </div>
              <div className="text-xs font-mono text-purple-400 uppercase tracking-wider mb-2">Stage 02</div>
              <h3 className="text-xl font-bold text-white mb-3">Recurrent Sequence Modeling</h3>
              <p className="text-slate-400 text-sm leading-relaxed mb-4">
                A 2-layer stacked LSTM network ($h = 256$, dropout = 0.3) receives the sequence of 16 frame embeddings.
                Models blink kinetics, eyelid closure speed, and yawn duration over time.
              </p>
              <ul className="text-xs text-slate-400 space-y-1.5 font-mono">
                <li className="flex items-center gap-2">
                  <span className="w-1.5 h-1.5 rounded-full bg-purple-400" /> Temporal Window: T = 16 frames
                </li>
                <li className="flex items-center gap-2">
                  <span className="w-1.5 h-1.5 rounded-full bg-purple-400" /> Hidden Dimensions: 256 (2 Layers)
                </li>
              </ul>
            </div>

            {/* Card 3: Focal Loss */}
            <div className="bg-slate-900/40 border border-white/10 rounded-2xl p-7 hover:border-rose-500/40 transition-all duration-300 relative group">
              <div className="w-12 h-12 rounded-xl bg-rose-500/10 border border-rose-500/20 flex items-center justify-center text-rose-400 mb-6 group-hover:scale-110 transition-transform">
                <Flame className="w-6 h-6" />
              </div>
              <div className="text-xs font-mono text-rose-400 uppercase tracking-wider mb-2">Stage 03</div>
              <h3 className="text-xl font-bold text-white mb-3">Focal Loss Optimization</h3>
              <p className="text-slate-400 text-sm leading-relaxed mb-4">
                Standard cross-entropy gets overwhelmed by alert frames. Morpheus employs Focal Loss ($\gamma = 2.0, \alpha = 0.25$)
                to dynamically down-weight easy alert samples and focus gradient updates on hard, safety-critical fatigue cues.
              </p>
              <ul className="text-xs text-slate-400 space-y-1.5 font-mono">
                <li className="flex items-center gap-2">
                  <span className="w-1.5 h-1.5 rounded-full bg-rose-400" /> Fatigue Recall: 84.6%
                </li>
                <li className="flex items-center gap-2">
                  <span className="w-1.5 h-1.5 rounded-full bg-rose-400" /> Safety-critical false negative drop: -31%
                </li>
              </ul>
            </div>
          </div>
        </div>
      </section>

      {/* ── 4. Benchmark Performance Metrics ── */}
      <section
        id="benchmarks"
        className="relative z-10 py-24 px-4 sm:px-6 lg:px-8 border-t border-white/[0.08] bg-gradient-to-b from-[#07090e] via-[#080b14] to-[#07090e]"
      >
        <div className="max-w-6xl mx-auto">
          <div className="text-center max-w-3xl mx-auto mb-16">
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full text-xs font-semibold tracking-wide bg-blue-500/10 text-blue-400 border border-blue-500/20 mb-4">
              <Activity className="w-3.5 h-3.5" />
              Empirical Evaluation
            </div>
            <h2 className="text-3xl sm:text-4xl font-extrabold tracking-tight text-white mb-4">
              Benchmarked on UTA-RLDD
            </h2>
            <p className="text-slate-400 text-sm sm:text-base">
              Trained and evaluated on the University of Texas at Arlington Real-Life Drowsiness Dataset across held-out test participants.
            </p>
          </div>

          {/* Metric KPI cards */}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4 sm:gap-6 mb-12">
            <div className="bg-slate-900/60 border border-white/10 rounded-2xl p-6 text-center">
              <div className="text-4xl sm:text-5xl font-black text-transparent bg-clip-text bg-gradient-to-r from-emerald-400 to-teal-200 font-mono mb-2">
                84.6%
              </div>
              <div className="text-xs uppercase tracking-wider text-slate-400 font-bold mb-1">Fatigue Recall</div>
              <p className="text-[11px] text-slate-500">Captures 11 out of 13 true drowsy windows</p>
            </div>

            <div className="bg-slate-900/60 border border-white/10 rounded-2xl p-6 text-center">
              <div className="text-4xl sm:text-5xl font-black text-transparent bg-clip-text bg-gradient-to-r from-indigo-400 to-cyan-300 font-mono mb-2">
                75.0%
              </div>
              <div className="text-xs uppercase tracking-wider text-slate-400 font-bold mb-1">Video-Level Acc</div>
              <p className="text-[11px] text-slate-500">Temporal majority vote aggregation</p>
            </div>

            <div className="bg-slate-900/60 border border-white/10 rounded-2xl p-6 text-center">
              <div className="text-4xl sm:text-5xl font-black text-transparent bg-clip-text bg-gradient-to-r from-purple-400 to-pink-300 font-mono mb-2">
                0.733
              </div>
              <div className="text-xs uppercase tracking-wider text-slate-400 font-bold mb-1">Macro F1-Score</div>
              <p className="text-[11px] text-slate-500">Harmonic mean across both classes</p>
            </div>

            <div className="bg-slate-900/60 border border-white/10 rounded-2xl p-6 text-center">
              <div className="text-4xl sm:text-5xl font-black text-transparent bg-clip-text bg-gradient-to-r from-amber-400 to-orange-300 font-mono mb-2">
                28 ms
              </div>
              <div className="text-xs uppercase tracking-wider text-slate-400 font-bold mb-1">Inference Latency</div>
              <p className="text-[11px] text-slate-500">Real-time edge CPU & GPU performance</p>
            </div>
          </div>

          {/* Model Comparison Table */}
          <div className="bg-slate-900/40 border border-white/10 rounded-2xl overflow-hidden shadow-2xl">
            <div className="p-5 border-b border-white/10 flex justify-between items-center bg-white/[0.02]">
              <span className="text-sm font-semibold text-white flex items-center gap-2">
                <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                Ablation & Baseline Comparison (Held-Out Test Set)
              </span>
              <a
                href="/Morpheus_Paper.pdf"
                target="_blank"
                rel="noreferrer"
                className="text-xs font-semibold text-indigo-400 hover:text-indigo-300 inline-flex items-center gap-1"
              >
                Full Paper Table <ArrowUpRight className="w-3.5 h-3.5" />
              </a>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs sm:text-sm">
                <thead>
                  <tr className="border-b border-white/5 text-slate-400 font-mono uppercase text-[11px] bg-white/[0.01]">
                    <th className="py-3 px-5">Model Variant</th>
                    <th className="py-3 px-5">Temporal Modeling</th>
                    <th className="py-3 px-5">Objective</th>
                    <th className="py-3 px-5">Fatigue Recall</th>
                    <th className="py-3 px-5">Clip Accuracy</th>
                    <th className="py-3 px-5">Macro F1</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/5 font-mono">
                  <tr className="text-slate-400 hover:bg-white/[0.02]">
                    <td className="py-3.5 px-5 font-sans font-medium text-slate-300">Single-Frame MobileNetV2</td>
                    <td className="py-3.5 px-5 text-slate-500">None (Static)</td>
                    <td className="py-3.5 px-5">Cross-Entropy</td>
                    <td className="py-3.5 px-5 text-amber-400">53.8%</td>
                    <td className="py-3.5 px-5">60.8%</td>
                    <td className="py-3.5 px-5">0.597</td>
                  </tr>
                  <tr className="text-slate-400 hover:bg-white/[0.02]">
                    <td className="py-3.5 px-5 font-sans font-medium text-slate-300">MobileNetV2 + 1-Layer GRU</td>
                    <td className="py-3.5 px-5">T = 16 (GRU)</td>
                    <td className="py-3.5 px-5">Cross-Entropy</td>
                    <td className="py-3.5 px-5 text-amber-400">69.2%</td>
                    <td className="py-3.5 px-5">69.6%</td>
                    <td className="py-3.5 px-5">0.692</td>
                  </tr>
                  <tr className="bg-indigo-500/10 text-white font-semibold">
                    <td className="py-3.5 px-5 font-sans flex items-center gap-2">
                      <span className="w-2 h-2 rounded-full bg-emerald-400" />
                      Morpheus (Ours)
                    </td>
                    <td className="py-3.5 px-5 text-indigo-300">T = 16 (2-Layer LSTM)</td>
                    <td className="py-3.5 px-5 text-indigo-300">Focal Loss (γ=2, α=0.25)</td>
                    <td className="py-3.5 px-5 text-emerald-400 font-bold">84.6%</td>
                    <td className="py-3.5 px-5 text-white font-bold">73.9%</td>
                    <td className="py-3.5 px-5 text-white font-bold">0.733</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </section>

      {/* ── 5. Footer ── */}
      <footer className="relative z-10 border-t border-white/10 bg-[#05070a] py-14 px-4 sm:px-6 lg:px-8">
        <div className="max-w-6xl mx-auto flex flex-col md:flex-row items-center justify-between gap-6">
          <div>
            <div className="flex items-center gap-3 mb-2">
              <span className="text-lg font-bold text-white tracking-wider font-mono">MORPHEUS®</span>
              <span className="text-xs bg-white/10 text-slate-300 px-2 py-0.5 rounded-full font-mono">
                v1.0-UTA-RLDD
              </span>
            </div>
            <p className="text-xs text-slate-500 max-w-md">
              A multimodal recurrent-convolutional framework for real-time human fatigue and engagement estimation in video streams.
            </p>
          </div>

          <div className="flex items-center gap-6 text-sm text-slate-400">
            <a href="#demo" className="hover:text-white transition-colors">
              Demo
            </a>
            <a href="#architecture" className="hover:text-white transition-colors">
              Architecture
            </a>
            <a href="#benchmarks" className="hover:text-white transition-colors">
              Benchmarks
            </a>
            <a
              href="/Morpheus_Paper.pdf"
              target="_blank"
              rel="noreferrer"
              className="hover:text-white transition-colors inline-flex items-center gap-1"
            >
              <FileText className="w-4 h-4 text-indigo-400" /> Paper
            </a>
            <a
              href="https://github.com/MukundBansal/ProjectMorpheus"
              target="_blank"
              rel="noreferrer"
              className="hover:text-white transition-colors inline-flex items-center gap-1"
            >
              <GithubIcon className="w-4 h-4" /> GitHub
            </a>
          </div>
        </div>

        <div className="max-w-6xl mx-auto mt-8 pt-6 border-t border-white/5 flex flex-col sm:flex-row items-center justify-between text-xs text-slate-600">
          <div>© {new Date().getFullYear()} Project Morpheus. Released under MIT License.</div>
          <div className="flex items-center gap-2 mt-2 sm:mt-0 font-mono">
            <span className="w-2 h-2 rounded-full bg-emerald-400 inline-block" />
            <span>FastAPI Inference Server Active</span>
          </div>
        </div>
      </footer>
    </div>
  )
}
