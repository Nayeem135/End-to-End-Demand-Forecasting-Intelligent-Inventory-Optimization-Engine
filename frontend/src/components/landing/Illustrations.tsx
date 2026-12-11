// Decorative SVG scenes for the landing page (no external images, so the demo works offline).
import { useId, type ReactNode } from 'react'

const INDIGO = '#4f46e5'
const INDIGO_SOFT = '#c7d2fe'
const AMBER = '#f59e0b'
const SKY = '#0ea5e9'
const EMERALD = '#10b981'
const ROSE = '#f43f5e'
const SLATE = '#cbd5e1'

/** A soft "desk" scene frame shared by the feature illustrations. */
function Scene({ label, children }: { label: string; children: ReactNode }) {
  const sky = useId()
  return (
    <svg viewBox="0 0 480 320" role="img" aria-label={label} className="h-auto w-full">
      <defs>
        <linearGradient id={sky} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#e0e7ff" />
          <stop offset="1" stopColor="#c7d2fe" />
        </linearGradient>
      </defs>
      <rect width="480" height="320" fill={`url(#${sky})`} />
      <circle cx="410" cy="56" r="70" fill="#fff" opacity="0.35" />
      <rect y="250" width="480" height="70" fill="#a5b4fc" opacity="0.45" />
      <ellipse cx="240" cy="262" rx="190" ry="10" fill="#6366f1" opacity="0.12" />
      {children}
    </svg>
  )
}

function Panel({ x, y, w, h }: { x: number; y: number; w: number; h: number }) {
  return <rect x={x} y={y} width={w} height={h} rx="12" fill="#fff" stroke="#e2e8f0" />
}

export function ForecastScene() {
  return (
    <Scene label="A demand forecast with an uncertainty band">
      <Panel x={60} y={44} w={360} h={210} />
      <rect x="84" y="64" width="120" height="10" rx="5" fill={INDIGO_SOFT} />
      <rect x="330" y="60" width="66" height="20" rx="10" fill="#eef2ff" />
      <text x="363" y="74" textAnchor="middle" fontSize="11" fontWeight="600" fill={INDIGO}>
        P10–P90
      </text>
      <path d="M84 232H400" stroke={SLATE} />
      <path d="M262 100V232" stroke="#94a3b8" strokeDasharray="4 4" />
      <path d="M262 150 L292 128 L322 140 L352 112 L382 124 L400 108 L400 196 L382 206 L352 192 L322 212 L292 200 L262 186 Z" fill={INDIGO_SOFT} opacity="0.8" />
      <path d="M84 190 L104 172 L124 196 L144 164 L164 182 L184 150 L204 176 L224 146 L244 170 L262 168" fill="none" stroke={INDIGO} strokeWidth="3" strokeLinejoin="round" />
      <path d="M262 168 L292 164 L322 176 L352 152 L382 166 L400 152" fill="none" stroke={INDIGO} strokeWidth="3" strokeDasharray="6 5" />
      <circle cx="262" cy="168" r="5" fill="#fff" stroke={INDIGO} strokeWidth="3" />
    </Scene>
  )
}

export function InventoryScene() {
  return (
    <Scene label="Stock level falling to the reorder point and being replenished">
      <Panel x={50} y={44} w={300} h={210} />
      <rect x="66" y="196" width="268" height="36" fill="#ffe4e6" />
      <text x="74" y="222" fontSize="11" fill={ROSE}>
        safety stock
      </text>
      <path d="M66 170H334" stroke={AMBER} strokeWidth="2" strokeDasharray="6 5" />
      <text x="320" y="164" fontSize="12" fontWeight="700" fill={AMBER}>
        s
      </text>
      <path d="M66 84 L130 172 L130 92 L198 176 L198 96 L262 170 L262 88 L334 166" fill="none" stroke={EMERALD} strokeWidth="3" strokeLinejoin="round" />
      <g>
        <rect x="372" y="176" width="44" height="40" rx="4" fill="#fcd34d" stroke="#d97706" />
        <rect x="420" y="176" width="40" height="40" rx="4" fill="#fde68a" stroke="#d97706" />
        <rect x="394" y="134" width="44" height="40" rx="4" fill="#fbbf24" stroke="#d97706" />
        <path d="M372 196h44M420 196h40M394 154h44" stroke="#d97706" opacity="0.5" />
        <rect x="362" y="216" width="108" height="10" rx="3" fill="#94a3b8" />
      </g>
    </Scene>
  )
}

export function SimulationScene() {
  const bars: [number, number, string][] = [
    [110, 170, AMBER],
    [190, 120, SKY],
    [270, 92, EMERALD],
  ]
  return (
    <Scene label="Simulated cost of three policies, the forecast-driven one lowest">
      <Panel x={70} y={40} w={250} h={214} />
      {bars.map(([x, h, c]) => (
        <rect key={x} x={x} y={232 - h} width="44" height={h} rx="6" fill={c} />
      ))}
      <path d="M86 232H304" stroke={SLATE} />
      <g transform="translate(292 70)">
        <circle r="14" fill="#d1fae5" />
        <path d="M0 -6V6M-5 1l5 5 5-5" stroke={EMERALD} strokeWidth="2.5" fill="none" strokeLinecap="round" />
      </g>
      <Panel x={340} y={84} w={110} h={120} />
      <rect x="352" y="96" width="86" height="14" rx="4" fill={INDIGO_SOFT} />
      {Array.from({ length: 12 }, (_, i) => (
        <rect key={i} x={354 + (i % 4) * 21} y={120 + Math.floor(i / 4) * 24} width="16" height="16" rx="3" fill={i < 9 ? '#a7f3d0' : '#e2e8f0'} />
      ))}
    </Scene>
  )
}

export function WhatIfScene() {
  const sliders = [0.35, 0.7, 0.5]
  return (
    <Scene label="Sliders for business assumptions next to an updated chart">
      <Panel x={40} y={52} w={190} h={196} />
      {sliders.map((v, i) => (
        <g key={i} transform={`translate(60 ${86 + i * 56})`}>
          <rect width="90" height="8" rx="4" fill={INDIGO_SOFT} />
          <rect y="22" width="150" height="6" rx="3" fill="#e2e8f0" />
          <rect y="22" width={150 * v} height="6" rx="3" fill={INDIGO} />
          <circle cx={150 * v} cy="25" r="9" fill="#fff" stroke={INDIGO} strokeWidth="3" />
        </g>
      ))}
      <Panel x={250} y={52} w={190} h={196} />
      <path d="M270 222H422" stroke={SLATE} />
      <path d="M270 200 C300 196 320 120 350 118 S400 160 422 150" fill="none" stroke={EMERALD} strokeWidth="3" />
      <path d="M270 190 C300 180 320 150 350 150 S400 176 422 172" fill="none" stroke="#94a3b8" strokeWidth="2" strokeDasharray="5 5" />
      <circle cx="350" cy="118" r="6" fill={EMERALD} />
      <rect x="270" y="70" width="70" height="10" rx="5" fill={INDIGO_SOFT} />
    </Scene>
  )
}

export function ModelsScene() {
  const rows: [number, string][] = [
    [150, EMERALD],
    [124, INDIGO],
    [104, SKY],
    [86, '#94a3b8'],
  ]
  return (
    <Scene label="A model leaderboard and a SHAP feature-importance chart">
      <Panel x={40} y={44} w={230} h={206} />
      {rows.map(([w, c], i) => (
        <g key={i} transform={`translate(60 ${70 + i * 44})`}>
          <circle cx="10" cy="10" r="10" fill={i === 0 ? '#fef3c7' : '#f1f5f9'} />
          <text x="10" y="14" textAnchor="middle" fontSize="11" fontWeight="700" fill={i === 0 ? '#d97706' : '#64748b'}>
            {i + 1}
          </text>
          <rect x="30" y="4" width={w} height="12" rx="6" fill={c} opacity={i === 0 ? 1 : 0.7} />
        </g>
      ))}
      <Panel x={290} y={70} w={160} h={170} />
      <path d="M370 86V226" stroke={SLATE} />
      {[60, -40, 44, -26, 20].map((w, i) => (
        <rect key={i} x={w > 0 ? 370 : 370 + w} y={94 + i * 26} width={Math.abs(w)} height="14" rx="3" fill={w > 0 ? ROSE : SKY} opacity="0.85" />
      ))}
    </Scene>
  )
}

export function TerminalScene() {
  const lines: [string, string][] = [
    ['make data', 'ingested · schema valid'],
    ['make train', 'forecasts · policies · simulation'],
    ['make test', 'all checks passed'],
    ['make run', 'dashboard on localhost:8080'],
  ]
  const bg = useId()
  return (
    <svg viewBox="0 0 480 320" role="img" aria-label="Terminal running the project in four commands" className="h-auto w-full">
      <defs>
        <linearGradient id={bg} x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#1e1b4b" />
          <stop offset="1" stopColor="#0f172a" />
        </linearGradient>
      </defs>
      <rect width="480" height="320" fill={`url(#${bg})`} />
      <circle cx="420" cy="60" r="90" fill={INDIGO} opacity="0.25" />
      <rect x="40" y="46" width="400" height="230" rx="12" fill="#0b1120" stroke="#334155" />
      <rect x="40" y="46" width="400" height="30" rx="12" fill="#1e293b" />
      {[AMBER, ROSE, EMERALD].map((c, i) => (
        <circle key={c} cx={62 + i * 18} cy="61" r="5" fill={c} />
      ))}
      {lines.map(([cmd, note], i) => (
        <g key={cmd} transform={`translate(60 ${108 + i * 42})`} fontFamily="ui-monospace, monospace" fontSize="14">
          <text fill="#818cf8">$</text>
          <text x="16" fill="#e2e8f0">
            {cmd}
          </text>
          <text x="0" y="18" fontSize="11" fill="#34d399">
            ✓ {note}
          </text>
        </g>
      ))}
    </svg>
  )
}

/** Faint shelves, boxes and a forecast line behind the hero text. */
export function HeroBackdrop() {
  const grid = useId()
  const glow = useId()
  return (
    <svg aria-hidden viewBox="0 0 1440 720" preserveAspectRatio="xMidYMid slice" className="absolute inset-0 h-full w-full">
      <defs>
        <pattern id={grid} width="48" height="48" patternUnits="userSpaceOnUse">
          <path d="M48 0H0V48" fill="none" stroke="#fff" strokeOpacity="0.05" />
        </pattern>
        <radialGradient id={glow}>
          <stop offset="0" stopColor="#818cf8" stopOpacity="0.45" />
          <stop offset="1" stopColor="#818cf8" stopOpacity="0" />
        </radialGradient>
      </defs>
      <rect width="1440" height="720" fill={`url(#${grid})`} />
      <circle cx="1120" cy="200" r="320" fill={`url(#${glow})`} />
      <path d="M0 520 C200 470 300 560 480 500 S760 380 900 420 S1200 300 1440 330 L1440 430 C1220 420 1080 500 900 520 S640 560 480 590 S200 560 0 610 Z" fill="#a5b4fc" opacity="0.08" />
      <path d="M0 565 C200 515 300 605 480 545 S760 425 900 465 S1200 345 1440 380" fill="none" stroke="#a5b4fc" strokeOpacity="0.35" strokeWidth="2" strokeDasharray="8 8" />
      <g stroke="#c7d2fe" strokeOpacity="0.16" strokeWidth="2" fill="none">
        {[0, 1, 2, 3, 4].map((i) => (
          <g key={i} transform={`translate(${520 + i * 190} 600)`}>
            <path d="M0 0V120M150 0V120M0 40H150M0 80H150" />
            <rect x="14" y="10" width="34" height="30" />
            <rect x="56" y="16" width="28" height="24" />
            <rect x="94" y="50" width="40" height="30" />
            <rect x="20" y="90" width="44" height="30" />
          </g>
        ))}
      </g>
    </svg>
  )
}
