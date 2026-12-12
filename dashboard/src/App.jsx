import { useState, useEffect } from "react";
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, ReferenceLine } from "recharts";
import { EWMA_VOL } from "./ewmaVol";

// ── Data ─────────────────────────────────────────────────────────────────────

const CALIBRATION = {
  S0: 6624.71, K: 6625, sigma_realised: 16.33, sigma_adjusted: 21.22,
  lambda: 0.971672, p: 43.4, u: 0.2333, d: -0.2595,
  risk_free: 4.3, T_days: 21,
};

const PRICES = { qae: 173.53, mc: 173.47, bs: 173.58, market: 173.70 };

const MC_CONVERGENCE = [
  { n: 10,     error: 87.2492 }, { n: 25,     error: 46.9850 },
  { n: 50,     error: 28.9638 }, { n: 100,    error: 16.4928 },
  { n: 250,    error: 13.1464 }, { n: 500,    error: 7.1111  },
  { n: 1000,   error: 6.2928  }, { n: 2500,   error: 3.9725  },
  { n: 5000,   error: 3.7212  }, { n: 10000,  error: 2.0577  },
  { n: 25000,  error: 1.1865  }, { n: 50000,  error: 0.8116  },
  { n: 100000, error: 0.4781  },
];

const QAE_CONVERGENCE = [
  { n: 3,    error: 554.1749 }, { n: 4,    error: 369.4499 },
  { n: 8,    error: 184.7250 }, { n: 16,   error: 92.3625  },
  { n: 40,   error: 36.9450  }, { n: 79,   error: 18.4725  },
  { n: 158,  error: 9.2362   }, { n: 393,  error: 3.6945   },
  { n: 786,  error: 1.8472   }, { n: 1571, error: 0.9236   },
  { n: 3927, error: 0.3694   }, { n: 7854, error: 0.1847   },
];

const VOL_SCENARIOS = {
  current:  { label: "Current Market",  sigma: 21.22, mc: 173.47, qae: 173.53, bs: 173.58 },
  highvol:  { label: "High Vol Regime", sigma: 42.1,  mc: 331.89, qae: 331.85, bs: 332.27 },
  lowvol:   { label: "Low Vol Regime",  sigma: 11.8,  mc: 101.78, qae: 101.74, bs: 102.05 },
};

// Generate log-normal distribution
function logNormalDist(S0, sigma, r, T, points = 200) {
  const mu    = Math.log(S0) + (r - 0.5 * sigma * sigma) * T;
  const sig   = sigma * Math.sqrt(T);
  const logMin = mu - 4 * sig;
  const logMax = mu + 4 * sig;
  const delta  = (logMax - logMin) / (points - 1); // uniform log-space step
  const data   = [];
  for (let i = 0; i < points; i++) {
    const logx = logMin + delta * i;
    const x    = Math.exp(logx);
    // pdf * delta = true probability weight for this bin (trapezoidal rule)
    // Note: NO division by x here — we integrate in log space, not price space
    const pdf  = Math.exp(-0.5 * ((logx - mu) / sig) ** 2) / (sig * Math.sqrt(2 * Math.PI));
    data.push({ price: Math.round(x), prob: +(pdf * delta * 1e6).toFixed(4) });
  }
  return data;
}

// ── Quantum Circuit Component ─────────────────────────────────────────────────

function QuantumCircuit({ animated }) {
  const [tick, setTick] = useState(0);

  useEffect(() => {
    if (!animated) return;
    const id = setInterval(() => setTick(t => t + 1), 40);
    return () => clearInterval(id);
  }, [animated]);

  const WIRES = 5;
  const WIRE_Y = (i) => 55 + i * 50;
  const GATES = [
    { x: 130, label: "H",    color: "#00f5d4" },
    { x: 240, label: "Ry",   color: "#f72585" },
    { x: 355, label: "CX",   color: "#7209b7" },
    { x: 465, label: "Ry",   color: "#f72585" },
    { x: 575, label: "QFT†", color: "#4cc9f0" },
    { x: 685, label: "M",    color: "#ffd60a" },
  ];

  const PERIOD = 120;
  const progress = (tick % PERIOD) / PERIOD; // 0 to 1
  const particleX = 90 + progress * 610;     // travels from x=90 to x=700

  // Which gate is currently being "hit"
  const activeGate = GATES.findIndex((g, i) => {
    const next = GATES[i + 1]?.x ?? 720;
    return particleX >= g.x - 20 && particleX < next - 20;
  });

  return (
    <svg viewBox="0 0 800 320" style={{ width: "100%", maxHeight: 320 }}>
      <defs>
        <filter id="glow2" x="-50%" y="-50%" width="200%" height="200%">
          <feGaussianBlur stdDeviation="4" result="blur" />
          <feMerge><feMergeNode in="blur" /><feMergeNode in="SourceGraphic" /></feMerge>
        </filter>
        <filter id="softglow" x="-30%" y="-30%" width="160%" height="160%">
          <feGaussianBlur stdDeviation="2" result="blur" />
          <feMerge><feMergeNode in="blur" /><feMergeNode in="SourceGraphic" /></feMerge>
        </filter>
        <radialGradient id="particleGrad">
          <stop offset="0%"   stopColor="#ffffff" stopOpacity="1" />
          <stop offset="40%"  stopColor="#00f5d4" stopOpacity="0.9" />
          <stop offset="100%" stopColor="#00f5d4" stopOpacity="0" />
        </radialGradient>
      </defs>

      {/* Wire labels */}
      {Array.from({ length: WIRES }).map((_, i) => (
        <text key={i} x={12} y={WIRE_Y(i) + 4} fill="#475569" fontSize={11} fontFamily="monospace">
          {i === 0 ? "|price⟩" : i === WIRES - 1 ? "|anc⟩" : `|q${i}⟩`}
        </text>
      ))}

      {/* Wires */}
      {Array.from({ length: WIRES }).map((_, i) => (
        <g key={i}>
          {/* Base wire */}
          <line x1={90} y1={WIRE_Y(i)} x2={720} y2={WIRE_Y(i)}
            stroke="#1e293b" strokeWidth={1.5} />
          {/* Lit portion behind particle */}
          <line x1={90} y1={WIRE_Y(i)} x2={Math.min(particleX, 720)} y2={WIRE_Y(i)}
            stroke="#00f5d4" strokeWidth={1.5}
            strokeOpacity={animated ? 0.4 : 0.15} />
        </g>
      ))}

      {/* CNOT vertical connector */}
      <line x1={355} y1={WIRE_Y(0)} x2={355} y2={WIRE_Y(WIRES - 1)}
        stroke={activeGate === 2 ? "#b45aff" : "#2d1b4e"}
        strokeWidth={1.5} strokeDasharray="4,3"
        style={{ transition: "stroke 0.1s" }} />
      <circle cx={355} cy={WIRE_Y(0)} r={5}
        fill={activeGate === 2 ? "#b45aff" : "#2d1b4e"}
        filter={activeGate === 2 ? "url(#softglow)" : ""} />

      {/* Gates */}
      {GATES.map((g, gi) => {
        const isActive = gi === activeGate && animated;
        const isMeasure = gi === GATES.length - 1;
        return Array.from({ length: WIRES }).map((_, wi) => {
          const isCNOTSkip = gi === 2 && wi > 0 && wi < WIRES - 1;
          if (isCNOTSkip) return null;
          const isCNOTTarget = gi === 2 && wi === WIRES - 1;

          if (isCNOTTarget) return (
            <g key={`${gi}-${wi}`}>
              <circle cx={g.x} cy={WIRE_Y(wi)} r={16}
                fill={isActive ? `${g.color}20` : "#0f172a"}
                stroke={g.color} strokeWidth={isActive ? 2.5 : 1.5}
                filter={isActive ? "url(#glow2)" : ""} />
              <line x1={g.x - 14} y1={WIRE_Y(wi)} x2={g.x + 14} y2={WIRE_Y(wi)}
                stroke={g.color} strokeWidth={1.5} />
              <line x1={g.x} y1={WIRE_Y(wi) - 14} x2={g.x} y2={WIRE_Y(wi) + 14}
                stroke={g.color} strokeWidth={1.5} />
            </g>
          );

          return (
            <g key={`${gi}-${wi}`}>
              <rect
                x={g.x - 20} y={WIRE_Y(wi) - 16} width={40} height={32} rx={5}
                fill={isActive ? `${g.color}25` : "#0a0f1e"}
                stroke={g.color}
                strokeWidth={isActive ? 2.5 : 1.2}
                filter={isActive ? "url(#glow2)" : ""}
                style={{ transition: "all 0.1s" }}
              />
              <text x={g.x} y={WIRE_Y(wi) + 5} textAnchor="middle"
                fill={isActive ? "#ffffff" : g.color}
                fontSize={gi === 4 ? 9 : 11} fontFamily="monospace" fontWeight="bold">
                {isMeasure && wi === WIRES - 1 ? "M" : g.label}
              </text>
            </g>
          );
        });
      })}

      {/* Travelling particle — one per wire, staggered */}
      {animated && Array.from({ length: WIRES }).map((_, i) => {
        const offset = (i * PERIOD / WIRES);
        const px = 90 + (((tick + offset) % PERIOD) / PERIOD) * 610;
        if (px > 720) return null;
        return (
          <g key={i}>
            {/* Trail */}
            <line
              x1={Math.max(90, px - 40)} y1={WIRE_Y(i)} x2={px} y2={WIRE_Y(i)}
              stroke="#00f5d4" strokeWidth={2}
              strokeOpacity={0.5}
            />
            {/* Particle */}
            <circle cx={px} cy={WIRE_Y(i)} r={5}
              fill="url(#particleGrad)" filter="url(#glow2)" />
          </g>
        );
      })}

      {/* Gate labels at bottom */}
      {GATES.map((g, gi) => (
        <text key={gi} x={g.x} y={308} textAnchor="middle"
          fill={gi === activeGate && animated ? g.color : "#334155"}
          fontSize={10} fontFamily="monospace"
          style={{ transition: "fill 0.1s" }}>
          {["Hadamard", "Rotation", "CNOT", "Payoff", "Inv QFT", "Measure"][gi]}
        </text>
      ))}
    </svg>
  );
}

// ── Pages ─────────────────────────────────────────────────────────────────────

function HeroPage() {
  const [count, setCount] = useState({ qae: 0, mc: 0, bs: 0, market: 0 });
  const [visible, setVisible] = useState(false);

  useEffect(() => {
    const showId = setTimeout(() => setVisible(true), 100);
    const duration = 1800;
    const steps = 60;
    const interval = duration / steps;
    let step = 0;
    const id = setInterval(() => {
      step++;
      const p = step / steps;
      const ease = 1 - Math.pow(1 - p, 3);
      setCount({
        qae:    +(PRICES.qae    * ease).toFixed(2),
        mc:     +(PRICES.mc     * ease).toFixed(2),
        bs:     +(PRICES.bs     * ease).toFixed(2),
        market: +(PRICES.market * ease).toFixed(2),
      });
      if (step >= steps) clearInterval(id);
    }, interval);
    return () => { clearTimeout(showId); clearInterval(id); };
  }, []);

  return (
    <div style={{ height: "100%", display: "flex", flexDirection: "column", justifyContent: "center", padding: "40px 60px", gap: 40 }}>
      {/* Title block */}
      <div style={{ opacity: visible ? 1 : 0, transform: visible ? "translateY(0)" : "translateY(30px)", transition: "all 0.8s cubic-bezier(0.16,1,0.3,1)" }}>
        <div style={{ fontSize: 11, letterSpacing: "0.25em", color: "#00f5d4", textTransform: "uppercase", marginBottom: 12, fontFamily: "monospace" }}>
          SPX European Call · 21-Day Expiry · EWMA Calibrated
        </div>
        <h1 style={{ fontSize: "clamp(36px, 5vw, 72px)", fontFamily: "'DM Serif Display', Georgia, serif", fontWeight: 400, lineHeight: 1.05, margin: 0, color: "#f1f5f9" }}>
          Quantum Amplitude<br />
          <span style={{ color: "#00f5d4" }}>Estimation</span> for<br />
          Option Pricing
        </h1>
        <p style={{ marginTop: 20, color: "#64748b", fontSize: 16, maxWidth: 520, lineHeight: 1.7, fontFamily: "'DM Sans', sans-serif" }}>
          Comparing classical Monte Carlo simulation against Quantum Amplitude Estimation on real SPX market data — demonstrating a provable quadratic speedup in convergence.
        </p>
      </div>

      {/* Price cards */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 16, opacity: visible ? 1 : 0, transform: visible ? "translateY(0)" : "translateY(20px)", transition: "all 0.8s cubic-bezier(0.16,1,0.3,1) 0.3s" }}>
        {[
          { label: "QAE Price",      value: count.qae,    accent: "#00f5d4", sub: "Quantum" },
          { label: "MC Price",       value: count.mc,     accent: "#7c3aed", sub: "Classical" },
          { label: "Black-Scholes",  value: count.bs,     accent: "#f59e0b", sub: "Analytical" },
          { label: "Market Mid",     value: count.market, accent: "#ef5350", sub: "TradingView" },
        ].map((c, i) => (
          <div key={i} style={{
            background: "linear-gradient(135deg, rgba(15,23,42,0.9), rgba(30,41,59,0.7))",
            border: `1px solid ${c.accent}30`,
            borderRadius: 12, padding: "20px 24px",
            backdropFilter: "blur(10px)",
            position: "relative", overflow: "hidden",
          }}>
            <div style={{ position: "absolute", top: 0, left: 0, right: 0, height: 2, background: c.accent, opacity: 0.7 }} />
            <div style={{ fontSize: 10, color: "#475569", letterSpacing: "0.15em", textTransform: "uppercase", fontFamily: "monospace", marginBottom: 4 }}>{c.sub}</div>
            <div style={{ fontSize: 11, color: "#94a3b8", marginBottom: 8, fontFamily: "'DM Sans', sans-serif" }}>{c.label}</div>
            <div style={{ fontSize: 32, fontFamily: "monospace", color: c.accent, fontWeight: 700, letterSpacing: "-1px" }}>
              ${c.value.toFixed(2)}
            </div>
          </div>
        ))}
      </div>

      {/* Key metrics row */}
      <div style={{ display: "flex", gap: 40, opacity: visible ? 1 : 0, transition: "opacity 0.8s 0.6s" }}>
        {[
          { label: "Quadratic Speedup", value: "1/N vs 1/√N" },
          { label: "Price Bins", value: "1,048,576" },
          { label: "Data Points", value: "3,525" },
          { label: "Model Error vs Market", value: "0.10%" },
        ].map((m, i) => (
          <div key={i} style={{ borderLeft: "2px solid #1e293b", paddingLeft: 16 }}>
            <div style={{ fontSize: 10, color: "#475569", textTransform: "uppercase", letterSpacing: "0.1em", fontFamily: "monospace" }}>{m.label}</div>
            <div style={{ fontSize: 20, color: "#e2e8f0", fontFamily: "monospace", marginTop: 4, fontWeight: 600 }}>{m.value}</div>
          </div>
        ))}
      </div>
    </div>
  );
}

function CircuitPage() {
  const [animating, setAnimating] = useState(true);

  return (
    <div style={{ height: "100%", padding: "40px 60px", display: "flex", flexDirection: "column", gap: 32 }}>
      <div>
        <div style={{ fontSize: 10, color: "#00f5d4", letterSpacing: "0.2em", textTransform: "uppercase", fontFamily: "monospace", marginBottom: 8 }}>Quantum Circuit</div>
        <h2 style={{ fontSize: 36, fontFamily: "'DM Serif Display', Georgia, serif", fontWeight: 400, color: "#f1f5f9", margin: 0 }}>
          How QAE Prices Options
        </h2>
      </div>

      <div style={{
        background: "linear-gradient(135deg, rgba(0,245,212,0.03), rgba(114,9,183,0.05))",
        border: "1px solid rgba(0,245,212,0.15)", borderRadius: 16, padding: "32px 40px",
        flex: 1, display: "flex", flexDirection: "column", justifyContent: "center",
      }}>
        <QuantumCircuit animated={animating} />

        <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 16, marginTop: 32 }}>
          {[
            { color: "#00f5d4", title: "State Preparation", desc: "Encode the risk-neutral log-normal distribution of S_T into 2²⁰ = 1,048,576 price bins as quantum amplitudes" },
            { color: "#f72585", title: "Payoff Encoding", desc: "Rotate ancilla qubit by arcsin(√payoff_norm) — encodes the discounted option payoff as a quantum amplitude" },
            { color: "#4cc9f0", title: "Amplitude Estimation", desc: "IQAE extracts E[payoff] with error ε in O(1/ε) oracle queries vs O(1/ε²) for classical Monte Carlo" },
          ].map((s, i) => (
            <div key={i} style={{ background: "rgba(15,23,42,0.6)", border: `1px solid ${s.color}25`, borderRadius: 10, padding: 16 }}>
              <div style={{ width: 6, height: 6, borderRadius: "50%", background: s.color, marginBottom: 10, boxShadow: `0 0 8px ${s.color}` }} />
              <div style={{ fontSize: 13, color: "#e2e8f0", fontWeight: 600, marginBottom: 6, fontFamily: "'DM Sans', sans-serif" }}>{s.title}</div>
              <div style={{ fontSize: 12, color: "#64748b", lineHeight: 1.6, fontFamily: "'DM Sans', sans-serif" }}>{s.desc}</div>
            </div>
          ))}
        </div>
      </div>

      <button onClick={() => setAnimating(a => !a)} style={{
        alignSelf: "flex-start", background: "transparent", border: "1px solid #00f5d4",
        color: "#00f5d4", padding: "8px 20px", borderRadius: 6, cursor: "pointer",
        fontFamily: "monospace", fontSize: 12, letterSpacing: "0.1em",
      }}>
        {animating ? "⏸ Pause Animation" : "▶ Resume Animation"}
      </button>
    </div>
  );
}

function DistributionPage({ scenario }) {
  const sc = VOL_SCENARIOS[scenario];
  const sigma = sc.sigma / 100;
  const data = logNormalDist(CALIBRATION.S0, sigma, CALIBRATION.risk_free / 100, CALIBRATION.T_days / 252);

  return (
    <div style={{ height: "100%", padding: "40px 60px", display: "flex", flexDirection: "column", gap: 24 }}>
      <div>
        <div style={{ fontSize: 10, color: "#f72585", letterSpacing: "0.2em", textTransform: "uppercase", fontFamily: "monospace", marginBottom: 8 }}>Risk-Neutral Distribution</div>
        <h2 style={{ fontSize: 36, fontFamily: "'DM Serif Display', Georgia, serif", fontWeight: 400, color: "#f1f5f9", margin: 0 }}>
          Where Does SPX End Up?
        </h2>
        <p style={{ color: "#64748b", fontSize: 14, marginTop: 8, fontFamily: "'DM Sans', sans-serif" }}>
          Log-normal distribution of S_T under Q measure · σ = {sc.sigma}% · T = 21 days
        </p>
      </div>

      <div style={{ flex: 1 }}>
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ top: 10, right: 30, left: 20, bottom: 10 }}>
            <defs>
              <linearGradient id="distGrad" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#f72585" stopOpacity={0.8} />
                <stop offset="100%" stopColor="#f72585" stopOpacity={0} />
              </linearGradient>
            </defs>
            <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
            <XAxis dataKey="price" stroke="#475569" tick={{ fontSize: 11, fontFamily: "monospace" }}
              tickFormatter={v => v.toLocaleString()} label={{ value: "Index Level", position: "insideBottom", offset: -5, fill: "#475569", fontSize: 12 }} />
            <YAxis stroke="#475569" tick={{ fontSize: 11, fontFamily: "monospace" }}
              label={{ value: "Density (×10⁻⁶)", angle: -90, position: "insideLeft", fill: "#475569", fontSize: 12 }} />
            <Tooltip contentStyle={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 8, fontFamily: "monospace", fontSize: 12 }}
              formatter={(v) => [v.toFixed(4), "Density"]} labelFormatter={v => `SPX ${v.toLocaleString()}`} />
            <ReferenceLine x={CALIBRATION.K} stroke="#00f5d4" strokeDasharray="6 3" label={{ value: `K=${CALIBRATION.K}`, fill: "#00f5d4", fontSize: 11, fontFamily: "monospace" }} />
            <Line type="monotone" dataKey="prob" stroke="#f72585" strokeWidth={2.5} dot={false} fill="url(#distGrad)" />
          </LineChart>
        </ResponsiveContainer>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 12 }}>
        {[
          { label: "QAE Price",  value: `$${sc.qae.toFixed(2)}`,  color: "#00f5d4" },
          { label: "MC Price",   value: `$${sc.mc.toFixed(2)}`,   color: "#7c3aed" },
          { label: "Volatility", value: `${sc.sigma}%`,           color: "#f59e0b" },
        ].map((s, i) => (
          <div key={i} style={{ background: "rgba(15,23,42,0.8)", border: `1px solid ${s.color}30`, borderRadius: 8, padding: "12px 16px", textAlign: "center" }}>
            <div style={{ fontSize: 10, color: "#475569", fontFamily: "monospace", letterSpacing: "0.1em" }}>{s.label}</div>
            <div style={{ fontSize: 24, color: s.color, fontFamily: "monospace", fontWeight: 700, marginTop: 4 }}>{s.value}</div>
          </div>
        ))}
      </div>
    </div>
  );
}

function VolCalibrationPage({ scenario, setScenario }) {
  const sc = VOL_SCENARIOS[scenario];
  const volData = EWMA_VOL.map(([date, vol]) => ({ date, vol }));

  return (
    <div style={{ height: "100%", padding: "40px 60px", display: "flex", flexDirection: "column", gap: 24 }}>
      <div>
        <div style={{ fontSize: 10, color: "#f59e0b", letterSpacing: "0.2em", textTransform: "uppercase", fontFamily: "monospace", marginBottom: 8 }}>EWMA Volatility</div>
        <h2 style={{ fontSize: 36, fontFamily: "'DM Serif Display', Georgia, serif", fontWeight: 400, color: "#f1f5f9", margin: 0 }}>
          Calibrating σ from Real Data
        </h2>
      </div>

      {/* Scenario toggles */}
      <div style={{ display: "flex", gap: 10 }}>
        {Object.entries(VOL_SCENARIOS).map(([key, val]) => (
          <button key={key} onClick={() => setScenario(key)} style={{
            padding: "8px 20px", borderRadius: 6, cursor: "pointer", fontFamily: "monospace", fontSize: 12,
            background: scenario === key ? "#f59e0b" : "transparent",
            border: `1px solid ${scenario === key ? "#f59e0b" : "#334155"}`,
            color: scenario === key ? "#0f172a" : "#94a3b8",
            transition: "all 0.2s", fontWeight: scenario === key ? 700 : 400,
          }}>
            {val.label}
          </button>
        ))}
      </div>

      <div style={{ flex: 1 }}>
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={volData} margin={{ top: 10, right: 30, left: 20, bottom: 10 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
            <XAxis dataKey="date" stroke="#475569" tick={{ fontSize: 11, fontFamily: "monospace" }} minTickGap={40}
              tickFormatter={d => new Date(d + "T12:00").toLocaleDateString("en-US", { month: "short", year: "numeric" })} />
            <YAxis stroke="#475569" tick={{ fontSize: 11, fontFamily: "monospace" }}
              label={{ value: "Annualised Vol (%)", angle: -90, position: "insideLeft", fill: "#475569", fontSize: 12 }} />
            <Tooltip contentStyle={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 8, fontFamily: "monospace", fontSize: 12 }}
              formatter={v => [`${v.toFixed(1)}%`, "EWMA Vol"]}
              labelFormatter={d => new Date(d + "T12:00").toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" })} />
            <ReferenceLine y={CALIBRATION.sigma_realised} stroke="#94a3b8" strokeDasharray="4 4"
              label={{ value: `Realised ${CALIBRATION.sigma_realised}%`, fill: "#94a3b8", fontSize: 11, fontFamily: "monospace", position: "insideBottomRight" }} />
            <ReferenceLine y={sc.sigma} stroke="#f59e0b" strokeDasharray="4 4"
              label={{ value: `Adjusted ${sc.sigma}%`, fill: "#f59e0b", fontSize: 11, fontFamily: "monospace", position: "insideTopLeft" }} />
            <Line type="monotone" dataKey="vol" stroke="#f59e0b" strokeWidth={2} dot={false} isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 12 }}>
        {[
          { label: "Optimal λ",          value: CALIBRATION.lambda.toFixed(4), color: "#f59e0b" },
          { label: "Realised σ",         value: `${CALIBRATION.sigma_realised}%`, color: "#94a3b8" },
          { label: "Adjusted σ (×1.3)", value: `${sc.sigma}%`, color: "#f59e0b" },
          { label: "Vol Risk Premium",   value: "×1.30", color: "#f43f5e" },
        ].map((s, i) => (
          <div key={i} style={{ background: "rgba(15,23,42,0.8)", border: `1px solid ${s.color}30`, borderRadius: 8, padding: "12px 16px", textAlign: "center" }}>
            <div style={{ fontSize: 10, color: "#475569", fontFamily: "monospace", letterSpacing: "0.1em" }}>{s.label}</div>
            <div style={{ fontSize: 22, color: s.color, fontFamily: "monospace", fontWeight: 700, marginTop: 4 }}>{s.value}</div>
          </div>
        ))}
      </div>
    </div>
  );
}

function ConvergencePage() {
  // Real data from Python output
  // MC:  slope=-0.528, anchor n=10000, err=2.0577
  // QAE: slope=-1.009, anchor n=79,    err=18.4725
  const minN = 3, maxN = 100000;

  // Left panel: log10 axes, fitted lines + scatter dots
  const extended = Array.from({ length: 150 }, (_, i) => {
    const n      = minN * Math.pow(maxN / minN, i / 149);
    const mcErr  = 2.0577  * Math.pow(10000 / n, -0.528);
    const qaeErr = 18.4725 * Math.pow(79    / n, -1.009);
    return { n: +n.toFixed(2), mcLine: +mcErr.toFixed(4), qaeLine: +qaeErr.toFixed(4) };
  });

  // Crossover point
  const crossoverIdx = extended.findIndex((d, i) =>
    i > 0 && extended[i-1].mcLine > extended[i-1].qaeLine && d.mcLine <= d.qaeLine
  );
  const crossoverN = crossoverIdx >= 0 ? extended[crossoverIdx].n : 45;

  // Right panel: natural log (ln) scatter + fitted lines — matching Python exactly
  // Python uses np.log (natural log)
  const mcLn  = MC_CONVERGENCE.map(d  => ({ logN: +Math.log(d.n).toFixed(3),  logE: +Math.log(d.error).toFixed(3)  }));
  const qaeLn = QAE_CONVERGENCE.map(d => ({ logN: +Math.log(d.n).toFixed(3),  logE: +Math.log(d.error).toFixed(3)  }));

  // Fitted lines in ln space: ln(error) = slope * ln(N) + intercept
  // MC:  intercept = ln(2.0577)  - (-0.528)*ln(10000)
  // QAE: intercept = ln(18.4725) - (-1.009)*ln(79)
  const mcIntercept  = Math.log(2.0577)  - (-0.528)  * Math.log(10000);
  const qaeIntercept = Math.log(18.4725) - (-1.009)  * Math.log(79);
  const lnRange = Array.from({ length: 80 }, (_, i) => {
    const logN   = Math.log(minN) + i * (Math.log(maxN) - Math.log(minN)) / 79;
    const mcFit  = -0.528  * logN + mcIntercept;
    const qaeFit = -1.009  * logN + qaeIntercept;
    return { logN: +logN.toFixed(3), mcFit: +mcFit.toFixed(3), qaeFit: +qaeFit.toFixed(3) };
  });

  return (
    <div style={{ height: "100%", padding: "32px 60px", display: "flex", flexDirection: "column", gap: 20 }}>
      <div>
        <div style={{ fontSize: 10, color: "#7c3aed", letterSpacing: "0.2em", textTransform: "uppercase", fontFamily: "monospace", marginBottom: 6 }}>Convergence Analysis</div>
        <h2 style={{ fontSize: 32, fontFamily: "'DM Serif Display', Georgia, serif", fontWeight: 400, color: "#f1f5f9", margin: 0 }}>
          Quadratic Speedup — Visualised
        </h2>
        <p style={{ color: "#64748b", fontSize: 13, marginTop: 6, fontFamily: "'DM Sans', sans-serif" }}>
          SPX Call · K=6625 · T=21d · σ=21.22% · True price=$173.53 · Crossover N≈45
        </p>
        <p style={{ color: "#475569", fontSize: 11, marginTop: 4, fontFamily: "'DM Sans', sans-serif" }}>
          Monte Carlo points are measured (mean error over 20 runs at each N). QAE points are IQAE&apos;s theoretical query bound, π/(4ε), as the circuit was run in simulation.
        </p>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 20, flex: 1, minHeight: 0 }}>

        {/* LEFT: Error vs N — log10 axes, matches Python left panel */}
        <div style={{ display: "flex", flexDirection: "column", minHeight: 0 }}>
          <div style={{ fontSize: 10, color: "#94a3b8", fontFamily: "monospace", letterSpacing: "0.1em", marginBottom: 6 }}>
            Error vs Computational Effort — Lines Extrapolated to Overlap
          </div>
          <div style={{ flex: 1, minHeight: 0 }}>
            <ResponsiveContainer width="100%" height="100%">
              <LineChart margin={{ top: 10, right: 20, left: 10, bottom: 30 }}>
                <CartesianGrid strokeDasharray="2 2" stroke="#1e293b" />
                <XAxis type="number" dataKey="n" scale="log" domain={[minN, maxN]}
                  stroke="#475569" tick={{ fontSize: 9, fontFamily: "monospace" }}
                  tickFormatter={v => {
                    if (v >= 10000) return `${v/1000}k`;
                    if (v >= 1000) return `${v/1000}k`;
                    return String(Math.round(v));
                  }}
                  label={{ value: "N (MC samples  /  QAE oracle queries)", position: "insideBottom", offset: -18, fill: "#475569", fontSize: 10 }} />
                <YAxis type="number" scale="log" domain={[0.01, 1000]}
                  stroke="#475569" tick={{ fontSize: 9, fontFamily: "monospace" }}
                  tickFormatter={v => v >= 100 ? `${v}` : v >= 1 ? `${v}` : `${v}`}
                  label={{ value: "Absolute Error ($)", angle: -90, position: "insideLeft", fill: "#475569", fontSize: 10 }} />
                <Tooltip contentStyle={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 6, fontFamily: "monospace", fontSize: 10 }}
                  formatter={(v, name) => [`$${Number(v).toFixed(3)}`, name]}
                  labelFormatter={v => `N = ${Number(v).toLocaleString()}`} />
                <Legend wrapperStyle={{ fontFamily: "monospace", fontSize: 10 }} />

                {/* Crossover vertical line */}
                <ReferenceLine data={extended} x={crossoverN} stroke="#22c55e" strokeDasharray="5,3" strokeWidth={1.5}
                  label={{ value: `Crossover ≈ N=${Math.round(crossoverN)}`, fill: "#22c55e", fontSize: 9, fontFamily: "monospace", position: "insideTopRight" }} />

                {/* Fitted lines */}
                <Line data={extended} type="monotone" dataKey="mcLine"  stroke="#4a9eff" strokeWidth={2}   dot={false} name="Classical MC  (slope=-0.53, theory -0.50)" />
                <Line data={extended} type="monotone" dataKey="qaeLine" stroke="#ef5350" strokeWidth={2}   dot={false} name="QAE          (slope=-1.01, theory -1.00)" />

                {/* Real MC scatter — blue circles */}
                <Line data={MC_CONVERGENCE} type="monotone" dataKey="error" stroke="#4a9eff" strokeWidth={0}
                  dot={{ r: 5, fill: "#4a9eff", stroke: "#4a9eff" }} legendType="none" />

                {/* Real QAE scatter — red squares (simulated with larger r) */}
                <Line data={QAE_CONVERGENCE} type="monotone" dataKey="error" stroke="#ef5350" strokeWidth={0}
                  dot={{ r: 5, fill: "#ef5350", stroke: "#ef5350", strokeWidth: 0 }} legendType="none" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* RIGHT: Log-Log slope fit — natural log, matches Python right panel */}
        <div style={{ display: "flex", flexDirection: "column", minHeight: 0 }}>
          <div style={{ fontSize: 10, color: "#94a3b8", fontFamily: "monospace", letterSpacing: "0.1em", marginBottom: 6 }}>
            Log-Log Slope Fit
          </div>
          <div style={{ flex: 1, minHeight: 0 }}>
            <ResponsiveContainer width="100%" height="100%">
              <LineChart margin={{ top: 10, right: 20, left: 10, bottom: 30 }}>
                <CartesianGrid strokeDasharray="2 2" stroke="#1e293b" />
                <XAxis type="number" dataKey="logN" domain={["auto","auto"]}
                  stroke="#475569" tick={{ fontSize: 9, fontFamily: "monospace" }}
                  tickFormatter={v => Number(v).toFixed(0)}
                  label={{ value: "log(N)", position: "insideBottom", offset: -18, fill: "#475569", fontSize: 10 }} />
                <YAxis type="number" dataKey="logE" domain={["auto","auto"]}
                  stroke="#475569" tick={{ fontSize: 9, fontFamily: "monospace" }}
                  tickFormatter={v => Number(v).toFixed(0)}
                  label={{ value: "log(Error)", angle: -90, position: "insideLeft", fill: "#475569", fontSize: 10 }} />
                <Tooltip contentStyle={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 6, fontFamily: "monospace", fontSize: 10 }}
                  formatter={(v, name) => [Number(v).toFixed(2), name]}
                  labelFormatter={v => `ln(N) = ${Number(v).toFixed(2)}`} />
                <Legend wrapperStyle={{ fontFamily: "monospace", fontSize: 10 }} />

                {/* Fitted lines */}
                <Line data={lnRange} type="monotone" dataKey="mcFit"  stroke="#4a9eff" strokeWidth={2} dot={false} name="MC  slope=-0.53  (theory -0.50)" />
                <Line data={lnRange} type="monotone" dataKey="qaeFit" stroke="#ef5350" strokeWidth={2} dot={false} name="QAE slope=-1.01 (theory -1.00)" />

                {/* MC scatter — blue circles */}
                <Line data={mcLn}  type="monotone" dataKey="logE" stroke="#4a9eff" strokeWidth={0}
                  dot={{ r: 5, fill: "#4a9eff" }} legendType="none" />

                {/* QAE scatter — red squares */}
                <Line data={qaeLn} type="monotone" dataKey="logE" stroke="#ef5350" strokeWidth={0}
                  dot={{ r: 6, fill: "#ef5350", strokeWidth: 2, stroke: "#ef5350" }} legendType="none" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 12 }}>
        {[
          { label: "MC Error Scaling",  value: "1/√N",  color: "#4a9eff", sub: "fitted slope -0.528  (theory -0.50)" },
          { label: "QAE Error Scaling", value: "1/N",   color: "#ef5350", sub: "fitted slope -1.009  (theory -1.00)" },
          { label: "Speedup Factor",    value: "1.91×", color: "#22c55e", sub: "crossover at N≈45" },
        ].map((s, i) => (
          <div key={i} style={{ background: "rgba(15,23,42,0.8)", border: `1px solid ${s.color}30`, borderRadius: 8, padding: "14px 20px", textAlign: "center" }}>
            <div style={{ fontSize: 10, color: "#475569", fontFamily: "monospace", letterSpacing: "0.1em" }}>{s.label}</div>
            <div style={{ fontSize: 30, color: s.color, fontFamily: "monospace", fontWeight: 700, marginTop: 4 }}>{s.value}</div>
            <div style={{ fontSize: 10, color: "#475569", fontFamily: "monospace", marginTop: 2 }}>{s.sub}</div>
          </div>
        ))}
      </div>
    </div>
  );
}

function PricingPage({ scenario }) {
  const sc = VOL_SCENARIOS[scenario];
  const methods = [
    { label: "QAE",          value: sc.qae,  color: "#2962ff", desc: "Quantum Amplitude Estimation" },
    { label: "Monte Carlo",  value: sc.mc,   color: "#2962ff", desc: "10⁵ GBM simulations" },
    { label: "Black-Scholes",value: sc.bs,   color: "#26a69a", desc: "Closed-form analytical" },
    { label: "Market Mid",   value: 173.70,  color: "#ef5350", desc: "TradingView bid/ask mid" },
  ];
  const maxVal = Math.max(...methods.map(m => m.value));

  return (
    <div style={{ height: "100%", padding: "40px 60px", display: "flex", flexDirection: "column", gap: 24 }}>
      <div>
        <div style={{ fontSize: 10, color: "#4cc9f0", letterSpacing: "0.2em", textTransform: "uppercase", fontFamily: "monospace", marginBottom: 8 }}>Price Comparison</div>
        <h2 style={{ fontSize: 36, fontFamily: "'DM Serif Display', Georgia, serif", fontWeight: 400, color: "#f1f5f9", margin: 0 }}>
          All Methods Agree
        </h2>
        <p style={{ color: "#64748b", fontSize: 14, marginTop: 8, fontFamily: "'DM Sans', sans-serif" }}>
          SPX Call · K={CALIBRATION.K} · σ={sc.sigma}% · Scenario: {sc.label}
        </p>
      </div>

      <div style={{ flex: 1, display: "flex", flexDirection: "column", gap: 16, justifyContent: "center" }}>
        {methods.map((m, i) => (
          <div key={i} style={{ display: "flex", alignItems: "center", gap: 16 }}>
            <div style={{ width: 120, textAlign: "right", fontFamily: "monospace", fontSize: 13, color: "#94a3b8", flexShrink: 0 }}>{m.label}</div>
            <div style={{ flex: 1, height: 44, background: "rgba(15,23,42,0.6)", borderRadius: 6, overflow: "hidden", border: "1px solid #1e293b", minWidth: 0 }}>
              <div style={{
                height: "100%", width: `${(m.value / maxVal) * 100}%`,
                background: `linear-gradient(90deg, ${m.color}30, ${m.color}80)`,
                borderRight: `2px solid ${m.color}`,
                transition: "width 1s cubic-bezier(0.16,1,0.3,1)",
                display: "flex", alignItems: "center", paddingLeft: 14,
              }}>
                <span style={{ fontFamily: "monospace", fontSize: 15, color: m.color, fontWeight: 700 }}>${m.value.toFixed(2)}</span>
              </div>
            </div>
            <div style={{ width: 200, fontSize: 11, color: "#475569", fontFamily: "'DM Sans', sans-serif", flexShrink: 0 }}>{m.desc}</div>
          </div>
        ))}
      </div>

      <div style={{ background: "rgba(0,245,212,0.05)", border: "1px solid rgba(0,245,212,0.15)", borderRadius: 10, padding: "16px 24px" }}>
        <div style={{ fontSize: 12, color: "#94a3b8", fontFamily: "'DM Sans', sans-serif", lineHeight: 1.7 }}>
          <span style={{ color: "#00f5d4", fontWeight: 600 }}>Key result:</span> All three models agree to within $0.25 on the ATM SPX call. The market mid of $173.70 vs our QAE price of $173.53 represents a <span style={{ color: "#00f5d4" }}>0.10% error</span> — within the bid-ask spread. The variance risk premium adjustment (×1.3) bridges the gap between realised and implied volatility.
        </div>
      </div>
    </div>
  );
}

// ── Payoff Page ───────────────────────────────────────────────────────────────

function PayoffPage({ scenario }) {
  const sc      = VOL_SCENARIOS[scenario];
  const sigma   = sc.sigma / 100;
  const S0      = CALIBRATION.S0;
  const K       = CALIBRATION.K;
  const r       = CALIBRATION.risk_free / 100;
  const T       = CALIBRATION.T_days / 252;
  const discount = Math.exp(-r * T);

  // ── MC animation state ──────────────────────────────────────────
  const N_PATHS = 30;
  const N_STEPS = 60;
  const TOTAL_TICKS = 180;
  const [paths, setPaths]     = useState([]);
  const [tick, setTick]       = useState(0);
  const [running, setRunning] = useState(true);

  // Pre-generate all paths once
  useEffect(() => {
    const dt = T / N_STEPS;
    const newPaths = Array.from({ length: N_PATHS }, () => {
      let s = S0;
      const pts = [s];
      for (let i = 1; i <= N_STEPS; i++) {
        // Box-Muller for smooth normal
        const u1 = Math.random(), u2 = Math.random();
        const z  = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
        s = s * Math.exp((r - 0.5*sigma*sigma)*dt + sigma*Math.sqrt(dt)*z);
        pts.push(s);
      }
      return pts;
    });
    setPaths(newPaths);
  }, [S0, T, r, sigma]);

  useEffect(() => {
    if (!running) return;
    const id = setInterval(() => setTick(t => {
      if (t >= TOTAL_TICKS) { setRunning(false); return t; }
      return t + 1;
    }), 16); // 60fps
    return () => clearInterval(id);
  }, [running, scenario]);

  // Reset when scenario changes
  useEffect(() => { setTick(0); setRunning(true); }, [scenario]);

  const visibleStep = Math.floor((tick / TOTAL_TICKS) * N_STEPS);

  // SVG coordinate helpers
  const SVG_W = 500, SVG_H = 200;
  const priceMin = S0 * 0.82, priceMax = S0 * 1.22;
  const px = (step) => (step / N_STEPS) * SVG_W;
  const py = (price) => SVG_H - ((price - priceMin) / (priceMax - priceMin)) * SVG_H;
  const ky  = py(K);

  // Running average
  const avgPrices = [];
  for (let s = 0; s <= visibleStep; s++) {
    const avg = paths.reduce((sum, p) => sum + (p[s] ?? p[p.length-1]), 0) / (paths.length || 1);
    avgPrices.push(avg);
  }

  // Distribution data
  const dist = logNormalDist(S0, sigma, r, T, 200);
  const expectedPayoff = dist.reduce((acc, d) => acc + (d.prob / 1e6) * Math.max(d.price - K, 0) * discount, 0);
  const pItm = dist.filter(d => d.price >= K).reduce((a, d) => a + d.prob / 1e6, 0);

  // Count ITM paths at current visible step
  const itmCount = paths.filter(p => (p[visibleStep] ?? p[p.length-1]) > K).length;

  return (
    <div style={{ height: "100%", padding: "32px 60px", display: "flex", flexDirection: "column", gap: 20 }}>
      <div>
        <div style={{ fontSize: 10, color: "#f72585", letterSpacing: "0.2em", textTransform: "uppercase", fontFamily: "monospace", marginBottom: 6 }}>Payoff Analysis</div>
        <h2 style={{ fontSize: 32, fontFamily: "'DM Serif Display', Georgia, serif", fontWeight: 400, color: "#f1f5f9", margin: 0 }}>
          What Are We Computing?
        </h2>
        <p style={{ color: "#64748b", fontSize: 13, marginTop: 6, fontFamily: "'DM Sans', sans-serif" }}>
          Option price = e^(−rT) · E[max(S_T − K, 0)] — average discounted payoff across all simulated paths
        </p>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 20, flex: 1, minHeight: 0 }}>

        {/* Left: MC path animation */}
        <div style={{ background: "rgba(15,23,42,0.8)", border: "1px solid #1e293b", borderRadius: 12, padding: "16px 20px", display: "flex", flexDirection: "column", gap: 10 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <div style={{ fontSize: 10, color: "#7c3aed", letterSpacing: "0.15em", textTransform: "uppercase", fontFamily: "monospace" }}>
              Monte Carlo — {N_PATHS} paths
            </div>
            <div style={{ display: "flex", gap: 8 }}>
              <button onClick={() => setRunning(r => !r)} style={{ background: "transparent", border: "1px solid #334155", color: "#94a3b8", padding: "3px 10px", borderRadius: 4, cursor: "pointer", fontFamily: "monospace", fontSize: 10 }}>
                {running ? "⏸" : "▶"}
              </button>
              <button onClick={() => { setTick(0); setRunning(true); }} style={{ background: "transparent", border: "1px solid #334155", color: "#94a3b8", padding: "3px 10px", borderRadius: 4, cursor: "pointer", fontFamily: "monospace", fontSize: 10 }}>
                ↺
              </button>
            </div>
          </div>

          <div style={{ flex: 1, position: "relative", minHeight: 0 }}>
            <svg viewBox={`0 0 ${SVG_W} ${SVG_H}`} style={{ width: "100%", height: "100%", display: "block" }}
              preserveAspectRatio="none">
              <defs>
                <filter id="pathglow">
                  <feGaussianBlur stdDeviation="1.5" result="blur"/>
                  <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
                </filter>
              </defs>

              {/* Background grid */}
              {[0.25, 0.5, 0.75].map(f => (
                <line key={f} x1={0} y1={SVG_H*f} x2={SVG_W} y2={SVG_H*f}
                  stroke="#1e293b" strokeWidth={0.5} />
              ))}
              {[0.25, 0.5, 0.75].map(f => (
                <line key={f} x1={SVG_W*f} y1={0} x2={SVG_W*f} y2={SVG_H}
                  stroke="#1e293b" strokeWidth={0.5} />
              ))}

              {/* Strike line */}
              <line x1={0} y1={ky} x2={SVG_W} y2={ky}
                stroke="#ffd60a" strokeWidth={1.2} strokeDasharray="5,4" strokeOpacity={0.8} />
              <rect x={SVG_W - 52} y={ky - 14} width={50} height={14} rx={2} fill="#0f172a" />
              <text x={SVG_W - 26} y={ky - 3} fill="#ffd60a" fontSize={9}
                fontFamily="monospace" textAnchor="middle">K={K}</text>

              {/* S0 start dot */}
              <circle cx={0} cy={py(S0)} r={3} fill="#94a3b8" />
              <text x={6} y={py(S0) - 4} fill="#94a3b8" fontSize={8} fontFamily="monospace">S₀</text>

              {/* Paths */}
              {paths.map((path, pi) => {
                if (visibleStep < 1) return null;
                const pts = path.slice(0, visibleStep + 1);
                const d = pts.map((price, i) => `${i === 0 ? 'M' : 'L'}${px(i).toFixed(1)},${py(price).toFixed(1)}`).join(' ');
                const endPrice = pts[pts.length - 1];
                const isItm = endPrice > K;
                return (
                  <path key={pi} d={d} fill="none"
                    stroke={isItm ? "#00f5d4" : "#7c3aed"}
                    strokeWidth={visibleStep >= N_STEPS ? (isItm ? 1.2 : 0.6) : 0.9}
                    strokeOpacity={visibleStep >= N_STEPS ? (isItm ? 0.85 : 0.25) : 0.5}
                    filter={isItm && visibleStep >= N_STEPS ? "url(#pathglow)" : ""}
                  />
                );
              })}

              {/* Running average */}
              {avgPrices.length > 1 && (() => {
                const d = avgPrices.map((price, i) =>
                  `${i === 0 ? 'M' : 'L'}${px(i).toFixed(1)},${py(price).toFixed(1)}`
                ).join(' ');
                return <path d={d} fill="none" stroke="#f59e0b" strokeWidth={2.2}
                  strokeOpacity={0.95} filter="url(#pathglow)" />;
              })()}

              {/* Terminal payoff dots when complete */}
              {visibleStep >= N_STEPS && paths.map((path, pi) => {
                const endPrice = path[N_STEPS];
                const isItm = endPrice > K;
                if (!isItm) return null;
                return (
                  <circle key={pi} cx={SVG_W} cy={py(endPrice)} r={3}
                    fill="#00f5d4" fillOpacity={0.9} />
                );
              })}
            </svg>
          </div>

          {/* Legend */}
          <div style={{ display: "flex", gap: 16, fontSize: 10, fontFamily: "monospace" }}>
            <span style={{ color: "#00f5d4" }}>— ITM ({itmCount} paths)</span>
            <span style={{ color: "#7c3aed" }}>— OTM ({N_PATHS - itmCount} paths)</span>
            <span style={{ color: "#f59e0b" }}>— Avg</span>
          </div>
        </div>

        {/* Right: distribution + payoff overlay using SVG directly */}
        <div style={{ background: "rgba(15,23,42,0.8)", border: "1px solid #1e293b", borderRadius: 12, padding: "16px 20px", display: "flex", flexDirection: "column", gap: 10 }}>
          <div style={{ fontSize: 10, color: "#f72585", letterSpacing: "0.15em", textTransform: "uppercase", fontFamily: "monospace" }}>
            Risk-Neutral Distribution & Payoff
          </div>
          <div style={{ flex: 1, minHeight: 0 }}>
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={dist.map(d => ({
                price:   d.price,
                density: d.prob,
                payoff:  Math.max(d.price - K, 0) / 10,
              }))} margin={{ top: 10, right: 20, left: 10, bottom: 30 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="price" stroke="#475569" type="number"
                  domain={["dataMin", "dataMax"]}
                  tick={{ fontSize: 9, fontFamily: "monospace" }}
                  tickFormatter={v => (v/1000).toFixed(1)+'k'}
                  label={{ value: "SPX at Expiry", position: "insideBottom", offset: -18, fill: "#475569", fontSize: 11 }} />
                <YAxis stroke="#475569" tick={{ fontSize: 9, fontFamily: "monospace" }} />
                <Tooltip contentStyle={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 6, fontFamily: "monospace", fontSize: 10 }}
                  formatter={(v, name) => name === "density"
                    ? [`${v.toFixed(3)}`, "Density ×10⁻⁶"]
                    : [`$${(v*10).toFixed(0)}`, "Payoff"]}
                  labelFormatter={v => `SPX ${Number(v).toLocaleString()}`} />
                {/* Strike marker as vertical reference — use a data point instead of ReferenceLine to avoid label overlap */}
                <ReferenceLine x={K} stroke="#ffd60a" strokeWidth={1.5} strokeDasharray="5,3"
                  label={{ value: "K", fill: "#ffd60a", fontSize: 10, fontFamily: "monospace", position: "insideBottomRight" }} />
                <Line type="monotone" dataKey="density" stroke="#7c3aed" strokeWidth={2.5} dot={false} name="density" />
                <Line type="monotone" dataKey="payoff"  stroke="#f72585" strokeWidth={2} dot={false}
                  strokeDasharray="6 3" name="payoff" connectNulls={false} />
                <Legend wrapperStyle={{ fontFamily: "monospace", fontSize: 10, paddingTop: 4 }}
                  formatter={v => v === "density" ? "Risk-neutral density" : "Payoff ÷10 (scaled)"} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Stat cards */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 12 }}>
        {[
          { label: "Expected Payoff",  value: `$${expectedPayoff.toFixed(2)}`, color: "#00f5d4", sub: "= option price" },
          { label: "P(ITM)",           value: `${(pItm*100).toFixed(1)}%`,     color: "#f72585", sub: "prob above K" },
          { label: "Strike K",         value: K.toLocaleString(),              color: "#ffd60a", sub: "exercise price" },
          { label: "Volatility σ",     value: `${sc.sigma}%`,                  color: "#7c3aed", sub: "annualised" },
        ].map((s, i) => (
          <div key={i} style={{ background: "rgba(15,23,42,0.8)", border: `1px solid ${s.color}30`, borderRadius: 8, padding: "10px 14px", textAlign: "center" }}>
            <div style={{ fontSize: 9, color: "#475569", fontFamily: "monospace", letterSpacing: "0.1em" }}>{s.label}</div>
            <div style={{ fontSize: 20, color: s.color, fontFamily: "monospace", fontWeight: 700, marginTop: 3 }}>{s.value}</div>
            <div style={{ fontSize: 9, color: "#334155", fontFamily: "monospace", marginTop: 2 }}>{s.sub}</div>
          </div>
        ))}
      </div>
    </div>
  );
}

// ── Motivation Page ────────────────────────────────────────────────────────────

function MotivationPage() {
  const [epsilon, setEpsilon] = useState(0.05);
  const [tick, setTick]       = useState(0);
  const [running, setRunning] = useState(true);

  const qaeQueries = Math.ceil(Math.PI / (4 * epsilon));
  const mcSamples  = Math.ceil(1 / (epsilon * epsilon));
  const speedup    = (mcSamples / qaeQueries).toFixed(1);

  const TOTAL_TICKS = 200;
  const qaeProgress = Math.min(tick / (TOTAL_TICKS * (qaeQueries / mcSamples)), 1);
  const mcProgress  = Math.min(tick / TOTAL_TICKS, 1);

  useEffect(() => {
    if (!running) return;
    const id = setInterval(() => setTick(t => {
      if (t >= TOTAL_TICKS) { setRunning(false); return t; }
      return t + 1;
    }), 50);
    return () => clearInterval(id);
  }, [running]);

  const chartData = Array.from({ length: 40 }, (_, i) => {
    const eps = 0.01 + i * (0.29 / 39);
    return { eps: +eps.toFixed(3), qae: Math.ceil(Math.PI / (4*eps)), mc: Math.ceil(1/(eps*eps)) };
  });

  return (
    <div style={{ height: "100%", padding: "32px 60px", display: "flex", flexDirection: "column", gap: 16 }}>
      <div>
        <div style={{ fontSize: 10, color: "#22c55e", letterSpacing: "0.2em", textTransform: "uppercase", fontFamily: "monospace", marginBottom: 6 }}>Why Quantum?</div>
        <h2 style={{ fontSize: 32, fontFamily: "'DM Serif Display', Georgia, serif", fontWeight: 400, color: "#f1f5f9", margin: 0 }}>
          The Computational Advantage
        </h2>
        <p style={{ color: "#64748b", fontSize: 13, marginTop: 6, fontFamily: "'DM Sans', sans-serif" }}>
          QAE needs O(1/ε) oracle queries vs O(1/ε²) for Monte Carlo — a provable quadratic speedup
        </p>
      </div>

      <div style={{ background: "rgba(15,23,42,0.8)", border: "1px solid rgba(34,197,94,0.2)", borderRadius: 10, padding: "14px 24px" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 16, marginBottom: 10 }}>
          <div style={{ fontFamily: "monospace", fontSize: 13, color: "#94a3b8" }}>
            Target precision ε =
          </div>
          <div style={{ fontSize: 22, color: "#22c55e", fontFamily: "monospace", fontWeight: 700 }}>{epsilon.toFixed(3)}</div>
          <div style={{ flex: 1 }} />
          <div style={{ fontSize: 10, color: "#22c55e", fontFamily: "monospace", background: "rgba(34,197,94,0.08)", padding: "3px 10px", borderRadius: 4 }}>
            {speedup}× speedup at this ε
          </div>
        </div>
        <input type="range" min={0.01} max={0.30} step={0.005} value={epsilon}
          onChange={e => { setEpsilon(+e.target.value); setTick(0); setRunning(true); }}
          style={{ width: "100%", accentColor: "#22c55e", cursor: "pointer" }} />
        <div style={{ display: "flex", justifyContent: "space-between", marginTop: 4 }}>
          <span style={{ fontFamily: "monospace", fontSize: 9, color: "#334155" }}>ε=0.01  precise</span>
          <span style={{ fontFamily: "monospace", fontSize: 9, color: "#334155" }}>ε=0.30  rough</span>
        </div>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 20, flex: 1 }}>
        <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
          <div style={{ background: "linear-gradient(135deg, rgba(0,245,212,0.05), rgba(0,245,212,0.02))", border: "1px solid rgba(0,245,212,0.2)", borderRadius: 10, padding: "18px 22px", flex: 1 }}>
            <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 8 }}>
              <div>
                <div style={{ fontSize: 10, color: "#00f5d4", letterSpacing: "0.15em", textTransform: "uppercase", fontFamily: "monospace" }}>Quantum QAE</div>
                <div style={{ fontSize: 11, color: "#475569", fontFamily: "'DM Sans', sans-serif", marginTop: 2 }}>O(1/ε) oracle queries</div>
              </div>
              <div style={{ fontFamily: "monospace", fontSize: 11, color: "#00f5d4", background: "rgba(0,245,212,0.1)", padding: "3px 10px", borderRadius: 4, alignSelf: "flex-start" }}>π/(4ε)</div>
            </div>
            <div style={{ fontSize: 48, fontFamily: "monospace", color: "#00f5d4", fontWeight: 700, letterSpacing: "-2px", lineHeight: 1 }}>
              {qaeQueries.toLocaleString()}
            </div>
            <div style={{ fontSize: 10, color: "#475569", fontFamily: "monospace", marginBottom: 12, marginTop: 4 }}>oracle queries needed</div>
            <div style={{ background: "#0f172a", borderRadius: 3, height: 6, overflow: "hidden" }}>
              <div style={{ height: "100%", width: `${qaeProgress * 100}%`, background: "linear-gradient(90deg, #00f5d4, #4cc9f0)", boxShadow: "0 0 6px #00f5d4", transition: "width 0.05s linear" }} />
            </div>
            {qaeProgress >= 1 && <div style={{ fontSize: 10, color: "#00f5d4", fontFamily: "monospace", marginTop: 6 }}>✓ Complete</div>}
          </div>

          <div style={{ background: "linear-gradient(135deg, rgba(124,58,237,0.05), rgba(124,58,237,0.02))", border: "1px solid rgba(124,58,237,0.2)", borderRadius: 10, padding: "18px 22px", flex: 1 }}>
            <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 8 }}>
              <div>
                <div style={{ fontSize: 10, color: "#7c3aed", letterSpacing: "0.15em", textTransform: "uppercase", fontFamily: "monospace" }}>Classical MC</div>
                <div style={{ fontSize: 11, color: "#475569", fontFamily: "'DM Sans', sans-serif", marginTop: 2 }}>O(1/ε²) samples</div>
              </div>
              <div style={{ fontFamily: "monospace", fontSize: 11, color: "#7c3aed", background: "rgba(124,58,237,0.1)", padding: "3px 10px", borderRadius: 4, alignSelf: "flex-start" }}>1/ε²</div>
            </div>
            <div style={{ fontSize: 48, fontFamily: "monospace", color: "#7c3aed", fontWeight: 700, letterSpacing: "-2px", lineHeight: 1 }}>
              {mcSamples.toLocaleString()}
            </div>
            <div style={{ fontSize: 10, color: "#475569", fontFamily: "monospace", marginBottom: 12, marginTop: 4 }}>samples needed</div>
            <div style={{ background: "#0f172a", borderRadius: 3, height: 6, overflow: "hidden" }}>
              <div style={{ height: "100%", width: `${mcProgress * 100}%`, background: "linear-gradient(90deg, #7c3aed, #a855f7)", boxShadow: "0 0 6px #7c3aed", transition: "width 0.05s linear" }} />
            </div>
            {mcProgress >= 1 && <div style={{ fontSize: 10, color: "#7c3aed", fontFamily: "monospace", marginTop: 6 }}>✓ Complete</div>}
          </div>
        </div>

        <div style={{ background: "rgba(15,23,42,0.8)", border: "1px solid #1e293b", borderRadius: 12, padding: "16px 16px 8px" }}>
          <div style={{ fontSize: 10, color: "#94a3b8", letterSpacing: "0.15em", textTransform: "uppercase", fontFamily: "monospace", marginBottom: 8 }}>
            Queries Required vs Precision ε
          </div>
          <ResponsiveContainer width="100%" height="85%">
            <LineChart data={chartData} margin={{ top: 10, right: 20, left: 10, bottom: 30 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="eps" stroke="#475569" tick={{ fontSize: 9, fontFamily: "monospace" }}
                label={{ value: "ε (precision)", position: "insideBottom", offset: -18, fill: "#475569", fontSize: 11 }} />
              <YAxis stroke="#475569" tick={{ fontSize: 9, fontFamily: "monospace" }} scale="log" type="number" domain={["auto", "auto"]}
                tickFormatter={v => v >= 1000 ? `${v/1000}k` : v} />
              <Tooltip contentStyle={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 6, fontFamily: "monospace", fontSize: 10 }}
                formatter={(v, name) => [v.toLocaleString(), name === "qae" ? "QAE queries" : "MC samples"]}
                labelFormatter={v => `ε = ${v}`} />
              <ReferenceLine x={epsilon} stroke="#22c55e" strokeDasharray="4 3"
                label={{ value: `ε=${epsilon}`, fill: "#22c55e", fontSize: 9, fontFamily: "monospace", position: "top" }} />
              <Legend wrapperStyle={{ fontFamily: "monospace", fontSize: 10 }}
                formatter={v => v === "qae" ? "QAE O(1/ε)" : "MC O(1/ε²)"} />
              <Line type="monotone" dataKey="qae" stroke="#00f5d4" strokeWidth={2.5} dot={false} />
              <Line type="monotone" dataKey="mc"  stroke="#7c3aed" strokeWidth={2.5} dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div style={{ display: "flex", alignItems: "center", gap: 16 }}>
        <div style={{ flex: 1, background: "rgba(34,197,94,0.06)", border: "1px solid rgba(34,197,94,0.25)", borderRadius: 10, padding: "14px 24px", display: "flex", alignItems: "center", gap: 20 }}>
          <div>
            <div style={{ fontSize: 9, color: "#22c55e", fontFamily: "monospace", letterSpacing: "0.15em" }}>SPEEDUP AT ε={epsilon.toFixed(3)}</div>
            <div style={{ fontSize: 40, color: "#22c55e", fontFamily: "monospace", fontWeight: 700, lineHeight: 1.1 }}>{speedup}×</div>
          </div>
          <div style={{ width: 1, height: 40, background: "#1e293b" }} />
          <div style={{ fontFamily: "monospace", fontSize: 12, color: "#64748b", lineHeight: 1.8 }}>
            <span style={{ color: "#00f5d4" }}>QAE</span> needs <span style={{ color: "#00f5d4", fontWeight: 700 }}>{qaeQueries.toLocaleString()}</span> oracle queries<br />
            <span style={{ color: "#7c3aed" }}>MC</span> needs <span style={{ color: "#7c3aed", fontWeight: 700 }}>{mcSamples.toLocaleString()}</span> random samples
          </div>
        </div>
        <button onClick={() => setRunning(r => !r)} style={{ background: "transparent", border: "1px solid #334155", color: "#94a3b8", padding: "10px 16px", borderRadius: 6, cursor: "pointer", fontFamily: "monospace", fontSize: 12 }}>
          {running ? "⏸" : "▶"}
        </button>
        <button onClick={() => { setTick(0); setRunning(true); }} style={{ background: "transparent", border: "1px solid #334155", color: "#94a3b8", padding: "10px 16px", borderRadius: 6, cursor: "pointer", fontFamily: "monospace", fontSize: 12 }}>
          ↺
        </button>
      </div>
    </div>
  );
}

// ── Whiteboard Circuit Page ───────────────────────────────────────────────────

// Pipeline diagram pieces (module level so they keep their identity between frames)
const PIPE_Y1 = 110;

function PipeBlock({ b, active, color }) {
  const lines = b.label.split("\n");
  return (
    <g>
      <rect x={b.x} y={PIPE_Y1 - 35} width={b.w} height={b.h} rx={6}
        fill={active ? `${color}18` : "#0a0f1e"}
        stroke={active ? color : "#334155"}
        strokeWidth={active ? 2.5 : 1.5}
        filter={active ? "url(#glow3)" : ""} />
      {lines.map((l, i) => (
        <text key={i} x={b.x + b.w/2} y={PIPE_Y1 - 35 + 22 + i*16} textAnchor="middle"
          fill={active ? "#fff" : color} fontSize={11} fontFamily="monospace" fontWeight="bold">{l}</text>
      ))}
      {b.sublabel && (
        <text x={b.x + b.w/2} y={PIPE_Y1 - 35 + b.h + 14} textAnchor="middle"
          fill="#334155" fontSize={9} fontFamily="monospace">{b.sublabel}</text>
      )}
    </g>
  );
}

function SmallBlock({ b, y, color }) {
  return (
    <g>
      <rect x={b.x} y={y - 16} width={b.w} height={32} rx={4}
        fill="#0a0f1e" stroke={color} strokeWidth={1.5} />
      <text x={b.x + b.w/2} y={y + 5} textAnchor="middle"
        fill={color} fontSize={12} fontFamily="monospace" fontWeight="bold">{b.label}</text>
    </g>
  );
}

function Particle({ x, y, color }) {
  return (
    <g>
      <circle cx={x} cy={y} r={6} fill={color} filter="url(#glow3)" fillOpacity={0.9} />
      <line x1={Math.max(0, x-30)} y1={y} x2={x} y2={y}
        stroke={color} strokeWidth={2} strokeOpacity={0.5} />
    </g>
  );
}

function WhiteboardCircuitPage() {
  const [tick, setTick]       = useState(0);
  const [running, setRunning] = useState(true);
  const PERIOD = 180;
  const phase  = Math.floor(tick / PERIOD); // 0=MC, 1=Payoff, 2=QAE

  useEffect(() => {
    if (!running) return;
    const id = setInterval(() => {
      setTick(t => (t + 1) % (PERIOD * 3));
    }, 30);
    return () => clearInterval(id);
  }, [running]);

  const localTick  = tick % PERIOD;
  const progress   = localTick / PERIOD; // 0→1 within current phase
  const W = 900, H = 480;

  // ── layout constants ────────────────────────────────────────────
  // Top row y
  const Y1 = PIPE_Y1, Y2 = 160;
  // Blocks x positions
  const BLK = {
    mc:     { x: 200, w: 110, h: 70, label: "Monte\nCarlo Op", sublabel: "repeat N·T" },
    payoff: { x: 460, w: 100, h: 70, label: "Payoff\nOp",      sublabel: "max(x−K,0)" },
    qae:    { x: 680, w: 80,  h: 70, label: "QAE",             sublabel: "k oracle\nqueries" },
  };
  // Bottom row y
  const Y3 = 330, Y4 = 380;
  const BLK2 = {
    p1: { x: 160, w: 44, label: "+1" },
    m1: { x: 250, w: 44, label: "−1" },
    qk: { x: 620, w: 44, label: "Qᵏ" },
    pi: { x: 700, w: 44, label: "π̂"  },
    x2: { x: 160, w: 44, label: "×"  },
    x3: { x: 250, w: 44, label: "×"  },
  };

  // particle x along each wire segment
  const particleX = (from, to) => from + (to - from) * progress;

  // active block highlight
  const isActive = (id) => {
    if (id === "mc"     && phase === 0) return true;
    if (id === "payoff" && phase === 1) return true;
    if (id === "qae"    && phase === 2) return true;
    return false;
  };

  // glow colour per phase
  const phaseColor = ["#f72585", "#00f5d4", "#ffd60a"][phase];

  return (
    <div style={{ height: "100%", padding: "32px 60px", display: "flex", flexDirection: "column", gap: 20 }}>
      <div>
        <div style={{ fontSize: 10, color: "#ffd60a", letterSpacing: "0.2em", textTransform: "uppercase", fontFamily: "monospace", marginBottom: 6 }}>Full QAE Pipeline</div>
        <h2 style={{ fontSize: 32, fontFamily: "'DM Serif Display', Georgia, serif", fontWeight: 400, color: "#f1f5f9", margin: 0 }}>
          Quantum Circuit Architecture
        </h2>
        <p style={{ color: "#64748b", fontSize: 13, marginTop: 6, fontFamily: "'DM Sans', sans-serif" }}>
          State preparation → Monte Carlo evolution → Payoff encoding → Amplitude estimation
        </p>
      </div>

      <div style={{ flex: 1, background: "linear-gradient(135deg, rgba(255,214,10,0.03), rgba(0,245,212,0.03))", border: "1px solid #1e293b", borderRadius: 16, padding: "8px", minHeight: 0 }}>
        <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "100%" }}>
          <defs>
            <filter id="glow3" x="-40%" y="-40%" width="180%" height="180%">
              <feGaussianBlur stdDeviation="4" result="blur"/>
              <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
            </filter>
            <filter id="softglow3" x="-20%" y="-20%" width="140%" height="140%">
              <feGaussianBlur stdDeviation="2" result="blur"/>
              <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
            </filter>
          </defs>

          {/* ── SECTION LABELS ── */}
          <text x={255} y={42} textAnchor="middle" fill="#334155" fontSize={9} fontFamily="monospace">── TOP LEVEL PIPELINE ──</text>
          <text x={255} y={290} textAnchor="middle" fill="#334155" fontSize={9} fontFamily="monospace">── MC STEP DETAIL ──</text>
          <text x={660} y={290} textAnchor="middle" fill="#334155" fontSize={9} fontFamily="monospace">── QAE ORACLE DETAIL ──</text>
          <line x1={20} y1={270} x2={880} y2={270} stroke="#1e293b" strokeWidth={1} strokeDasharray="4,4" />

          {/* ── TOP ROW: WIRES ── */}
          {/* |x⟩ wire */}
          <line x1={20} y1={Y1} x2={W-20} y2={Y1} stroke="#1e293b" strokeWidth={1.5} />
          {/* |c⟩ wire */}
          <line x1={20} y1={Y2} x2={BLK.mc.x} y2={Y2} stroke="#1e293b" strokeWidth={1.5} />
          {/* Between MC and Payoff */}
          <line x1={BLK.mc.x + BLK.mc.w} y1={Y1} x2={BLK.payoff.x} y2={Y1} stroke="#1e293b" strokeWidth={1.5} />
          <line x1={BLK.mc.x + BLK.mc.w} y1={Y2} x2={BLK.payoff.x} y2={Y2} stroke="#1e293b" strokeWidth={1.5} />
          {/* Between Payoff and QAE */}
          <line x1={BLK.payoff.x + BLK.payoff.w} y1={Y1} x2={BLK.qae.x} y2={Y1} stroke="#1e293b" strokeWidth={1.5} />
          <line x1={BLK.payoff.x + BLK.payoff.w} y1={Y2} x2={BLK.qae.x} y2={Y2} stroke="#1e293b" strokeWidth={1.5} />
          {/* After QAE */}
          <line x1={BLK.qae.x + BLK.qae.w} y1={Y1} x2={W-20} y2={Y1} stroke="#1e293b" strokeWidth={1.5} />

          {/* Wire labels */}
          <text x={22} y={Y1 - 8} fill="#64748b" fontSize={11} fontFamily="monospace">|x⟩ = |S₀⟩</text>
          <text x={22} y={Y2 + 16} fill="#64748b" fontSize={11} fontFamily="monospace">|c⟩</text>
          <text x={W - 18} y={Y1 - 8} fill="#64748b" fontSize={11} fontFamily="monospace" textAnchor="end">|x⟩</text>
          <text x={W - 18} y={Y2 + 16} fill="#64748b" fontSize={11} fontFamily="monospace" textAnchor="end">E(Option)</text>
          <text x={22} y={Y1 + 4} fill="#475569" fontSize={9} fontFamily="monospace">n-bit price reg</text>

          {/* Ry(θ) gate on |c⟩ wire */}
          <rect x={100} y={Y2 - 16} width={44} height={32} rx={4}
            fill="#0a0f1e" stroke="#f72585" strokeWidth={1.5} />
          <text x={122} y={Y2 + 5} textAnchor="middle" fill="#f72585" fontSize={10} fontFamily="monospace" fontWeight="bold">Ry(θ)</text>
          {/* |c⟩ enters Ry */}
          <line x1={20} y1={Y2} x2={100} y2={Y2} stroke="#f72585" strokeWidth={1} strokeOpacity={0.4} />
          {/* Ry feeds into MC block bottom */}
          <line x1={144} y1={Y2} x2={BLK.mc.x} y2={Y2} stroke="#f72585" strokeWidth={1} strokeOpacity={0.4} />
          <line x1={BLK.mc.x + BLK.mc.w/2} y1={Y1 + 35} x2={BLK.mc.x + BLK.mc.w/2} y2={Y1 + 35 + 18} stroke="#f72585" strokeWidth={1} strokeDasharray="3,3" strokeOpacity={0.5} />
          <text x={BLK.mc.x + BLK.mc.w/2} y={Y1 + 70} textAnchor="middle" fill="#f72585" fontSize={8} fontFamily="monospace">↑ repeat N·T</text>

          {/* Arrow to E(Option) */}
          <polygon points={`${W-24},${Y2} ${W-8},${Y2-5} ${W-8},${Y2+5}`} fill="#ffd60a" />
          <text x={W-10} y={Y2+4} fill="#ffd60a" fontSize={10} fontFamily="monospace" textAnchor="start"> </text>

          {/* ── TOP ROW: BLOCKS ── */}
          <PipeBlock b={BLK.mc}     active={isActive("mc")}     color="#f72585" />
          <PipeBlock b={BLK.payoff} active={isActive("payoff")} color="#00f5d4" />
          <PipeBlock b={BLK.qae}    active={isActive("qae")}    color="#ffd60a" />

          {/* "Encodes max(x-K,0)" label under Payoff */}
          <text x={BLK.payoff.x + BLK.payoff.w/2} y={Y1 + 52} textAnchor="middle"
            fill="#00f5d4" fontSize={9} fontFamily="monospace" fillOpacity={0.6}>Encodes max(x−K,0)</text>

          {/* ── BOTTOM LEFT: MC STEP DETAIL ── */}
          {/* |x⟩ wire */}
          <line x1={100} y1={Y3} x2={500} y2={Y3} stroke="#1e293b" strokeWidth={1.5} />
          {/* |c⟩ wire */}
          <line x1={100} y1={Y4} x2={500} y2={Y4} stroke="#1e293b" strokeWidth={1.5} />

          <text x={102} y={Y3 - 8} fill="#64748b" fontSize={10} fontFamily="monospace">|x⟩</text>
          <text x={102} y={Y4 + 16} fill="#64748b" fontSize={10} fontFamily="monospace">|c⟩</text>
          <text x={490} y={Y3 - 8} fill="#64748b" fontSize={10} fontFamily="monospace" textAnchor="end">|x±1⟩</text>
          <text x={490} y={Y4 + 16} fill="#64748b" fontSize={10} fontFamily="monospace" textAnchor="end">|c⟩</text>

          <SmallBlock b={BLK2.p1} y={Y3} color="#f72585" />
          <SmallBlock b={BLK2.m1} y={Y3} color="#f72585" />
          <SmallBlock b={BLK2.x2} y={Y4} color="#f72585" />
          <SmallBlock b={BLK2.x3} y={Y4} color="#f72585" />

          {/* vertical connectors between top and bottom blocks */}
          <line x1={BLK2.p1.x + 22} y1={Y3 + 16} x2={BLK2.x2.x + 22} y2={Y4 - 16}
            stroke="#f72585" strokeWidth={1} strokeDasharray="3,3" strokeOpacity={0.4} />
          <line x1={BLK2.m1.x + 22} y1={Y3 + 16} x2={BLK2.x3.x + 22} y2={Y4 - 16}
            stroke="#f72585" strokeWidth={1} strokeDasharray="3,3" strokeOpacity={0.4} />

          {/* ── BOTTOM RIGHT: QAE ORACLE DETAIL ── */}
          <line x1={560} y1={Y3 + 25} x2={780} y2={Y3 + 25} stroke="#1e293b" strokeWidth={1.5} />
          <text x={562} y={Y3 + 17} fill="#64748b" fontSize={10} fontFamily="monospace">|obj⟩</text>

          <SmallBlock b={BLK2.qk} y={Y3 + 25} color="#ffd60a" />
          <SmallBlock b={BLK2.pi} y={Y3 + 25} color="#ffd60a" />

          <text x={660} y={Y3 + 65} textAnchor="middle"
            fill="#ffd60a" fontSize={9} fontFamily="monospace" fillOpacity={0.7}>↑ repeat Q k times</text>

          {/* ── ANIMATED PARTICLES ── */}
          {/* Phase 0: particle moves through MC block on x wire */}
          {phase === 0 && (
            <>
              <Particle x={particleX(20, BLK.mc.x + BLK.mc.w)} y={Y1} color="#f72585" />
              <Particle x={particleX(144, BLK.mc.x + BLK.mc.w)} y={Y2} color="#f72585" />
              {/* Also animate bottom detail */}
              <Particle x={particleX(100, 500)} y={Y3} color="#f72585" />
            </>
          )}

          {/* Phase 1: particle moves through Payoff block */}
          {phase === 1 && (
            <>
              <Particle x={particleX(BLK.mc.x + BLK.mc.w, BLK.payoff.x + BLK.payoff.w)} y={Y1} color="#00f5d4" />
              <Particle x={particleX(BLK.mc.x + BLK.mc.w, BLK.payoff.x + BLK.payoff.w)} y={Y2} color="#00f5d4" />
            </>
          )}

          {/* Phase 2: particle moves through QAE block */}
          {phase === 2 && (
            <>
              <Particle x={particleX(BLK.payoff.x + BLK.payoff.w, W - 20)} y={Y1} color="#ffd60a" />
              <Particle x={particleX(BLK.payoff.x + BLK.payoff.w, W - 20)} y={Y2} color="#ffd60a" />
              {/* Bottom QAE detail */}
              <Particle x={particleX(560, 780)} y={Y3 + 25} color="#ffd60a" />
            </>
          )}

          {/* Phase indicator dots */}
          {[
            { label: "MC Op", color: "#f72585",  p: 0 },
            { label: "Payoff", color: "#00f5d4", p: 1 },
            { label: "QAE",   color: "#ffd60a",  p: 2 },
          ].map((s, i) => (
            <g key={i}>
              <circle cx={W - 140 + i * 45} cy={H - 20} r={5}
                fill={phase === s.p ? s.color : "#1e293b"}
                filter={phase === s.p ? "url(#softglow3)" : ""} />
              <text x={W - 140 + i * 45} y={H - 6} textAnchor="middle"
                fill={phase === s.p ? s.color : "#334155"} fontSize={8} fontFamily="monospace">{s.label}</text>
            </g>
          ))}
        </svg>
      </div>

      {/* Phase description + controls */}
      <div style={{ display: "flex", alignItems: "center", gap: 16 }}>
        <div style={{ flex: 1, background: `rgba(${phase===0?"247,37,133":phase===1?"0,245,212":"255,214,10"},0.06)`,
          border: `1px solid rgba(${phase===0?"247,37,133":phase===1?"0,245,212":"255,214,10"},0.2)`,
          borderRadius: 10, padding: "12px 20px" }}>
          <div style={{ fontFamily: "monospace", fontSize: 11, color: phaseColor, letterSpacing: "0.1em", marginBottom: 4 }}>
            {["PHASE 1 — MONTE CARLO EVOLUTION", "PHASE 2 — PAYOFF ENCODING", "PHASE 3 — AMPLITUDE ESTIMATION"][phase]}
          </div>
          <div style={{ fontSize: 12, color: "#64748b", fontFamily: "'DM Sans', sans-serif" }}>
            {[
              "The price register |x⟩=|S₀⟩ evolves under the MC operator — applying Ry(θ) rotations and ±1 steps N·T times to simulate GBM. |c⟩ carries the coin qubit controlling up/down moves.",
              "The Payoff operator acts on |x⟩ and |obj⟩ to encode max(x−K, 0) as a rotation angle on the objective qubit — arcsin(√payoff_norm). This is the function QAE will estimate.",
              "QAE applies the Grover operator Qᵏ to the |obj⟩ register k times, then measures via the phase estimation unitary π̂. The amplitude of |obj=1⟩ gives E[payoff] directly.",
            ][phase]}
          </div>
        </div>
        <button onClick={() => setRunning(r => !r)} style={{ background: "transparent", border: "1px solid #334155", color: "#94a3b8", padding: "10px 16px", borderRadius: 6, cursor: "pointer", fontFamily: "monospace", fontSize: 12 }}>
          {running ? "⏸" : "▶"}
        </button>
        <button onClick={() => { setTick(0); setRunning(true); }} style={{ background: "transparent", border: "1px solid #334155", color: "#94a3b8", padding: "10px 16px", borderRadius: 6, cursor: "pointer", fontFamily: "monospace", fontSize: 12 }}>
          ↺
        </button>
      </div>
    </div>
  );
}

// ── Main App ──────────────────────────────────────────────────────────────────

const PAGES = [
  { id: "hero",         label: "Overview",     icon: "◈" },
  { id: "circuit",      label: "Circuit",      icon: "⟨ψ|" },
  { id: "wbcircuit",    label: "Pipeline",     icon: "⬡" },
  { id: "payoff",       label: "Payoff",       icon: "∫" },
  { id: "motivation",   label: "Why Quantum",  icon: "" },
  { id: "volatility",   label: "Volatility",   icon: "σ" },
  { id: "convergence",  label: "Convergence",  icon: "→" },
  { id: "pricing",      label: "Pricing",      icon: "$" },
];

// The deck is laid out for a widescreen. Smaller windows get the same layout scaled down to fit,
// like a slide, instead of a squashed one.
const STAGE_W = 1280, STAGE_H = 820;

function measureStage() {
  const w = window.innerWidth, h = window.innerHeight;
  const scale = Math.min(w / STAGE_W, h / STAGE_H);
  return { scale: scale < 1 ? scale : 1, portrait: h > w };
}

function useStage() {
  const [stage, setStage] = useState(measureStage);
  useEffect(() => {
    const onResize = () => setStage(measureStage());
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);
  return stage;
}

export default function App() {
  const [page, setPage]         = useState("hero");
  const [scenario, setScenario] = useState("current");
  const [fullscreen, setFullscreen] = useState(false);
  const { scale, portrait } = useStage();
  const scaled = scale < 1;

  // Fullscreen API
  useEffect(() => {
    const onFsChange = () => setFullscreen(!!document.fullscreenElement);
    document.addEventListener("fullscreenchange", onFsChange);
    return () => document.removeEventListener("fullscreenchange", onFsChange);
  }, []);

  const toggleFullscreen = () => {
    if (!document.fullscreenElement) {
      document.documentElement.requestFullscreen().catch(() => {});
    } else {
      document.exitFullscreen();
    }
  };

  // Keyboard: left/right arrow to navigate pages, F for fullscreen, Escape exits
  useEffect(() => {
    const onKey = (e) => {
      if (e.key === "f" || e.key === "F") { toggleFullscreen(); return; }
      if (e.key === "ArrowRight") {
        setPage(p => {
          const idx = PAGES.findIndex(pg => pg.id === p);
          return PAGES[(idx + 1) % PAGES.length].id;
        });
      }
      if (e.key === "ArrowLeft") {
        setPage(p => {
          const idx = PAGES.findIndex(pg => pg.id === p);
          return PAGES[(idx - 1 + PAGES.length) % PAGES.length].id;
        });
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const deck = (
    <div style={{
      width: scaled ? STAGE_W : "100vw", height: scaled ? STAGE_H : "100vh",
      background: "#030712", color: "#e2e8f0",
      display: "flex", flexDirection: "column", overflow: "hidden", position: "relative",
      fontFamily: "'DM Sans', system-ui, sans-serif",
      ...(scaled && {
        position: "absolute",
        left: (window.innerWidth - STAGE_W * scale) / 2,
        top: portrait ? 24 : (window.innerHeight - STAGE_H * scale) / 2,
        transform: `scale(${scale})`, transformOrigin: "top left",
      }),
    }}>
      {/* Slowly drifting glow (CSS animation, see index.html) */}
      <div className="bg-drift" aria-hidden="true" />

      {/* Grid overlay */}
      <div style={{
        position: "absolute", inset: 0, pointerEvents: "none", opacity: 0.03,
        backgroundImage: "linear-gradient(#00f5d4 1px, transparent 1px), linear-gradient(90deg, #00f5d4 1px, transparent 1px)",
        backgroundSize: "60px 60px",
      }} />

      {/* Top bar */}
      <div style={{
        display: "flex", alignItems: "center", justifyContent: "space-between",
        padding: "0 40px", height: 56, flexShrink: 0,
        borderBottom: "1px solid #0f172a",
        background: "rgba(3,7,18,0.8)", backdropFilter: "blur(10px)",
      }}>
        <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <div style={{ width: 28, height: 28, border: "1.5px solid #00f5d4", borderRadius: 6, display: "flex", alignItems: "center", justifyContent: "center", fontSize: 14, color: "#00f5d4" }}>Q</div>
          <span style={{ fontFamily: "monospace", fontSize: 13, color: "#64748b", letterSpacing: "0.05em" }}>
            QAE · SPX · K=6625 · T=21d · σ={VOL_SCENARIOS[scenario].sigma}%
          </span>
        </div>

        <nav style={{ display: "flex", gap: 4 }}>
          {PAGES.map(p => (
            <button key={p.id} onClick={() => setPage(p.id)} style={{
              padding: "6px 14px", borderRadius: 6, cursor: "pointer", border: "none",
              background: page === p.id ? "rgba(0,245,212,0.1)" : "transparent",
              color: page === p.id ? "#00f5d4" : "#475569",
              fontFamily: "monospace", fontSize: 11, letterSpacing: "0.08em",
              transition: "all 0.15s",
              borderBottom: page === p.id ? "1px solid #00f5d4" : "1px solid transparent",
            }}>
              <span style={{ marginRight: 6, opacity: 0.7 }}>{p.icon}</span>{p.label}
            </button>
          ))}
        </nav>

        <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <div style={{ fontFamily: "monospace", fontSize: 11, color: "#334155" }}>
            SPX data to Mar 18, 2026
          </div>
          <button onClick={toggleFullscreen} title="Fullscreen (F)" style={{
            background: fullscreen ? "rgba(0,245,212,0.1)" : "transparent",
            border: `1px solid ${fullscreen ? "#00f5d4" : "#1e293b"}`,
            color: fullscreen ? "#00f5d4" : "#475569",
            width: 32, height: 32, borderRadius: 6, cursor: "pointer",
            display: "flex", alignItems: "center", justifyContent: "center",
            fontSize: 14, transition: "all 0.15s", flexShrink: 0,
          }}>
            {fullscreen ? "⊡" : "⛶"}
          </button>
        </div>
      </div>

      {/* Page content */}
      <div style={{ flex: 1, overflow: "auto", position: "relative" }}>
        {page === "hero"         && <HeroPage />}
        {page === "circuit"      && <CircuitPage />}
        {page === "wbcircuit"    && <WhiteboardCircuitPage />}
        {page === "payoff"       && <PayoffPage scenario={scenario} />}
        {page === "motivation"   && <MotivationPage />}
        {page === "volatility"   && <VolCalibrationPage scenario={scenario} setScenario={setScenario} />}
        {page === "convergence"  && <ConvergencePage />}
        {page === "pricing"      && <PricingPage scenario={scenario} />}
      </div>

      {/* Bottom bar */}
      <div style={{
        height: 36, borderTop: "1px solid #0f172a", display: "flex", alignItems: "center",
        padding: "0 40px", gap: 32, background: "rgba(3,7,18,0.8)",
        flexShrink: 0,
      }}>
        {[
          { label: "QAE", value: `$${PRICES.qae}`, color: "#00f5d4" },
          { label: "MC",  value: `$${PRICES.mc}`,  color: "#7c3aed" },
          { label: "BS",  value: `$${PRICES.bs}`,  color: "#f59e0b" },
          { label: "MKT", value: `$${PRICES.market}`, color: "#ef5350" },
        ].map((t, i) => (
          <div key={i} style={{ display: "flex", gap: 8, alignItems: "center", fontFamily: "monospace", fontSize: 11 }}>
            <span style={{ color: "#334155" }}>{t.label}</span>
            <span style={{ color: t.color }}>{t.value}</span>
          </div>
        ))}
        <div style={{ marginLeft: "auto", fontSize: 10, color: "#1e293b", fontFamily: "monospace" }}>
          EWMA λ={CALIBRATION.lambda} · q=20 · 2²⁰ bins
        </div>
      </div>
    </div>
  );

  if (!scaled) return deck;
  return (
    <div style={{ position: "fixed", inset: 0, background: "#030712", overflow: "hidden" }}>
      {deck}
      {portrait && (
        <p style={{
          position: "absolute", left: 24, right: 24, top: 24 + STAGE_H * scale + 24, margin: 0,
          textAlign: "center", color: "#94a3b8", fontSize: 14, lineHeight: 1.6,
          fontFamily: "'DM Sans', system-ui, sans-serif",
        }}>
          This is a presentation built for a wide screen.<br />Turn your phone sideways for a bigger view.
        </p>
      )}
    </div>
  );
}
