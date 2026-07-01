"use client";

import { useEffect, useMemo, useState } from "react";

const API = process.env.NEXT_PUBLIC_API_BASE || "http://127.0.0.1:8000";
const STREAM = process.env.NEXT_PUBLIC_STREAM_URL || "http://127.0.0.1:8090/stream.mjpg";

const CLASS = {
  hole: { color: "#dc2626", label: "Hole" },
  oil_stain: { color: "#b45309", label: "Oil stain" },
  color_stain: { color: "#7c3aed", label: "Colour stain" },
};
const ORDER = ["hole", "oil_stain", "color_stain"];

/* ----------------------------- data hook ------------------------------ */
function useStats() {
  const [stats, setStats] = useState(null);
  const [online, setOnline] = useState(false);
  useEffect(() => {
    let alive = true;
    const load = async () => {
      try {
        const r = await fetch(`${API}/api/stats/live/`, { cache: "no-store" });
        const d = await r.json();
        if (alive) { setStats(d); setOnline(true); }
      } catch {
        if (alive) setOnline(false);
      }
    };
    load();
    const id = setInterval(load, 2000);
    return () => { alive = false; clearInterval(id); };
  }, []);
  return { stats, online };
}

/* --------------------------- gauge (signature) ------------------------- */
function pointOnArc(cx, cy, r, value) {
  const a = Math.PI * (1 - value / 100); // 0% -> left (π), 100% -> right (0)
  return [cx + r * Math.cos(a), cy - r * Math.sin(a)];
}
function arcPath(cx, cy, r, v0, v1) {
  const [x0, y0] = pointOnArc(cx, cy, r, v0);
  const [x1, y1] = pointOnArc(cx, cy, r, v1);
  return `M ${x0} ${y0} A ${r} ${r} 0 0 1 ${x1} ${y1}`;
}
function zoneColor(v) {
  if (v >= 90) return "#15803d";
  if (v >= 70) return "#e8a317";
  return "#dc2626";
}

function YieldGauge({ value }) {
  const v = Math.max(0, Math.min(100, value ?? 0));
  const cx = 130, cy = 122, r = 96;
  const [nx, ny] = pointOnArc(cx, cy, r - 16, v);
  const col = zoneColor(v);
  return (
    <svg viewBox="0 0 260 150" width="100%" role="img"
         aria-label={`Yield ${v} percent`}>
      {/* track */}
      <path d={arcPath(cx, cy, r, 0, 100)} fill="none" stroke="var(--mist-2)" strokeWidth="16" strokeLinecap="round" />
      {/* zones */}
      <path d={arcPath(cx, cy, r, 0, 70)} fill="none" stroke="#dc2626" strokeWidth="16" strokeLinecap="round" opacity="0.9" />
      <path d={arcPath(cx, cy, r, 70, 90)} fill="none" stroke="#e8a317" strokeWidth="16" strokeLinecap="round" opacity="0.9" />
      <path d={arcPath(cx, cy, r, 90, 100)} fill="none" stroke="#15803d" strokeWidth="16" strokeLinecap="round" opacity="0.9" />
      {/* ticks */}
      {Array.from({ length: 11 }, (_, i) => i * 10).map((t) => {
        const [x1, y1] = pointOnArc(cx, cy, r + 12, t);
        const [x2, y2] = pointOnArc(cx, cy, r + 4, t);
        return <line key={t} x1={x1} y1={y1} x2={x2} y2={y2} stroke="var(--ink-faint)" strokeWidth="1.5" />;
      })}
      {/* needle */}
      <line x1={cx} y1={cy} x2={nx} y2={ny} stroke={col} strokeWidth="3.5"
            strokeLinecap="round" style={{ transition: "all .6s cubic-bezier(.2,.8,.2,1)" }} />
      <circle cx={cx} cy={cy} r="6" fill={col} />
      {/* readout */}
      <text x={cx} y={cy - 26} textAnchor="middle"
            style={{ font: "700 40px var(--font-display)", fill: "var(--ink)" }}>
        {v.toFixed(1)}
      </text>
      <text x={cx} y={cy - 8} textAnchor="middle"
            style={{ font: "500 11px var(--font-mono)", letterSpacing: ".14em", fill: "var(--ink-faint)" }}>
        YIELD&nbsp;%
      </text>
    </svg>
  );
}

/* ----------------------------- class bars ------------------------------ */
function ClassBars({ breakdown }) {
  const total = ORDER.reduce((s, k) => s + (breakdown?.[k] || 0), 0);
  const max = Math.max(1, ...ORDER.map((k) => breakdown?.[k] || 0));
  return (
    <div style={{ display: "grid", gap: 16 }}>
      {ORDER.map((k) => {
        const n = breakdown?.[k] || 0;
        const pct = total ? Math.round((n / total) * 100) : 0;
        return (
          <div key={k}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", marginBottom: 6 }}>
              <span style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 14 }}>
                <span style={{ width: 10, height: 10, borderRadius: 3, background: CLASS[k].color }} />
                {CLASS[k].label}
              </span>
              <span className="mono" style={{ fontSize: 13, color: "var(--ink-soft)" }}>
                {n} · {pct}%
              </span>
            </div>
            <div style={{ background: "var(--mist-2)", borderRadius: 6, height: 10, overflow: "hidden" }}>
              <div style={{ width: `${(n / max) * 100}%`, height: "100%", background: CLASS[k].color,
                            borderRadius: 6, transition: "width .5s ease" }} />
            </div>
          </div>
        );
      })}
    </div>
  );
}

/* ------------------------------ sparkline ------------------------------ */
function Trend({ events }) {
  const data = useMemo(() => (events ? [...events].reverse().map((e) => e.defect_count) : []), [events]);
  const W = 520, H = 120, pad = 8;
  if (data.length < 2) {
    return <div style={{ color: "var(--ink-faint)", fontSize: 13, padding: "36px 0", textAlign: "center" }}>
      Trend appears once frames are inspected.
    </div>;
  }
  const max = Math.max(1, ...data);
  const step = (W - pad * 2) / (data.length - 1);
  const pts = data.map((v, i) => [pad + i * step, H - pad - (v / max) * (H - pad * 2)]);
  const line = pts.map((p, i) => `${i ? "L" : "M"} ${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(" ");
  const area = `${line} L ${pts[pts.length - 1][0].toFixed(1)} ${H - pad} L ${pad} ${H - pad} Z`;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" preserveAspectRatio="none" style={{ display: "block" }}>
      <defs>
        <linearGradient id="tg" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#e8a317" stopOpacity="0.28" />
          <stop offset="100%" stopColor="#e8a317" stopOpacity="0" />
        </linearGradient>
      </defs>
      <path d={area} fill="url(#tg)" />
      <path d={line} fill="none" stroke="#b9791a" strokeWidth="2" strokeLinejoin="round" />
    </svg>
  );
}

/* --------------------------- live viewport ----------------------------- */
function LiveViewport() {
  const [ok, setOk] = useState(true);
  const [nonce, setNonce] = useState(0);
  const src = `${STREAM}?t=${nonce}`;
  const retry = () => { setOk(true); setNonce((n) => n + 1); };
  // auto-retry every 4s while offline
  useEffect(() => {
    if (ok) return;
    const id = setTimeout(retry, 4000);
    return () => clearTimeout(id);
  }, [ok]);

  const Corner = ({ s }) => (
    <span style={{ position: "absolute", width: 16, height: 16, borderColor: "rgba(255,255,255,.7)",
      borderStyle: "solid", borderWidth: 0, ...s }} />
  );
  return (
    <div className="card" style={{ overflow: "hidden", display: "flex", flexDirection: "column" }}>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", padding: "14px 16px" }}>
        <div>
          <div className="eyebrow">Live inspection feed</div>
          <h3 style={{ fontSize: 17, marginTop: 2 }}>Camera viewport</h3>
        </div>
        <div style={{ display: "flex", gap: 14 }}>
          {ORDER.map((k) => (
            <span key={k} style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12, color: "var(--ink-soft)" }}>
              <span style={{ width: 9, height: 9, borderRadius: 2, background: CLASS[k].color }} />
              {CLASS[k].label}
            </span>
          ))}
        </div>
      </div>
      <div style={{ position: "relative", background: "#0e1726", aspectRatio: "16 / 10",
                    display: "flex", alignItems: "center", justifyContent: "center" }}>
        {ok ? (
          // eslint-disable-next-line @next/next/no-img-element
          <img key={nonce} src={src} alt="Live inspection feed with detections"
               onError={() => setOk(false)}
               style={{ width: "100%", height: "100%", objectFit: "contain" }} />
        ) : (
          <div style={{ textAlign: "center", color: "#9fb0c9", padding: 24 }}>
            <div className="mono" style={{ fontSize: 12, letterSpacing: ".14em", marginBottom: 8 }}>NO SIGNAL</div>
            <div style={{ fontSize: 14, marginBottom: 14, maxWidth: 320 }}>
              Start the edge service to begin streaming inspected frames.
            </div>
            <button onClick={retry} style={{ background: "var(--brand)", color: "#1a1204", border: "none",
              borderRadius: 8, padding: "8px 16px", font: "600 13px var(--font-body)", cursor: "pointer" }}>
              Reconnect
            </button>
          </div>
        )}
        <Corner s={{ top: 10, left: 10, borderTopWidth: 2, borderLeftWidth: 2 }} />
        <Corner s={{ top: 10, right: 10, borderTopWidth: 2, borderRightWidth: 2 }} />
        <Corner s={{ bottom: 10, left: 10, borderBottomWidth: 2, borderLeftWidth: 2 }} />
        <Corner s={{ bottom: 10, right: 10, borderBottomWidth: 2, borderRightWidth: 2 }} />
      </div>
    </div>
  );
}

/* ------------------------------ KPI card ------------------------------- */
function Kpi({ label, value, sub, accent }) {
  return (
    <div className="card" style={{ padding: "16px 18px" }}>
      <div className="eyebrow">{label}</div>
      <div className="mono" style={{ fontSize: 30, fontWeight: 600, marginTop: 8, color: accent || "var(--ink)" }}>
        {value}
      </div>
      {sub && <div style={{ fontSize: 12, color: "var(--ink-faint)", marginTop: 2 }}>{sub}</div>}
    </div>
  );
}

/* ------------------------------- page ---------------------------------- */
export default function Console() {
  const { stats, online } = useStats();
  const s = stats || {};
  const yieldPct = s.yield_pct ?? 0;
  const verdict = yieldPct >= 90 ? "PASS" : "REVIEW";

  return (
    <main className="wrap">
      {/* header */}
      <header style={{ display: "flex", alignItems: "center", justifyContent: "space-between",
                       flexWrap: "wrap", gap: 12, marginBottom: 22 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <div style={{ width: 34, height: 34, borderRadius: 9, background: "var(--ink)",
            display: "flex", alignItems: "center", justifyContent: "center", color: "var(--brand)",
            fontFamily: "var(--font-display)", fontWeight: 700, fontSize: 20 }}>◆</div>
          <div>
            <div style={{ fontFamily: "var(--font-display)", fontWeight: 700, fontSize: 20, lineHeight: 1 }}>
              MagicQC
            </div>
            <div className="eyebrow" style={{ marginTop: 3 }}>Fabric Inspection Console</div>
          </div>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 10, fontSize: 13, color: "var(--ink-soft)" }}>
          <span className={`live-dot ${online ? "" : "off"}`} />
          <span className="mono">{online ? "LIVE" : "OFFLINE"}</span>
          {stats && <span className="mono" style={{ color: "var(--ink-faint)" }}>
            · {new Date(stats.generated_at).toLocaleTimeString()}
          </span>}
        </div>
      </header>

      <div className="stack">
        {/* hero: live feed + gauge */}
        <section className="grid-hero">
          <LiveViewport />
          <div className="card" style={{ padding: "18px 18px 8px", display: "flex", flexDirection: "column" }}>
            <div className="eyebrow">Roll quality</div>
            <YieldGauge value={yieldPct} />
            <div style={{ display: "flex", justifyContent: "center", marginTop: -6, marginBottom: 14 }}>
              <span style={{ padding: "5px 14px", borderRadius: 999, fontSize: 13, fontWeight: 600,
                background: verdict === "PASS" ? "var(--pass-bg)" : "#fff6e6",
                color: verdict === "PASS" ? "var(--pass)" : "var(--brand-deep)" }}>
                {verdict === "PASS" ? "Within tolerance" : "Needs review"}
              </span>
            </div>
          </div>
        </section>

        {/* KPIs */}
        <section className="grid-kpi">
          <Kpi label="Frames inspected" value={s.total_frames ?? "—"} />
          <Kpi label="Defect rate" value={s.defect_rate_pct != null ? `${s.defect_rate_pct}%` : "—"}
               accent="var(--fail)" sub={`${s.fail_frames ?? 0} of ${s.total_frames ?? 0} frames`} />
          <Kpi label="Defects found" value={s.total_defects ?? "—"} accent="var(--brand-deep)" />
          <Kpi label="Rolls" value={s.rolls ?? "—"} />
        </section>

        {/* class + trend */}
        <section className="grid-2">
          <div className="card" style={{ padding: 20 }}>
            <div className="eyebrow">Defects by class</div>
            <h3 style={{ fontSize: 17, margin: "2px 0 18px" }}>Distribution</h3>
            <ClassBars breakdown={s.class_breakdown} />
          </div>
          <div className="card" style={{ padding: 20 }}>
            <div className="eyebrow">Recent activity</div>
            <h3 style={{ fontSize: 17, margin: "2px 0 12px" }}>Defects per frame</h3>
            <Trend events={s.recent_events} />
          </div>
        </section>

        {/* recent table */}
        <section className="card" style={{ padding: 20 }}>
          <div className="eyebrow">Inspection log</div>
          <h3 style={{ fontSize: 17, margin: "2px 0 14px" }}>Recent frames</h3>
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 13.5 }}>
            <thead>
              <tr style={{ color: "var(--ink-faint)", textAlign: "left", fontFamily: "var(--font-mono)", fontSize: 11 }}>
                <th style={{ padding: "8px 6px", fontWeight: 500, textTransform: "uppercase", letterSpacing: ".1em" }}>Roll</th>
                <th style={{ fontWeight: 500, textTransform: "uppercase", letterSpacing: ".1em" }}>Frame</th>
                <th style={{ fontWeight: 500, textTransform: "uppercase", letterSpacing: ".1em" }}>Verdict</th>
                <th style={{ fontWeight: 500, textTransform: "uppercase", letterSpacing: ".1em" }}>Defects</th>
              </tr>
            </thead>
            <tbody>
              {(s.recent_events || []).slice(0, 12).map((e, i) => (
                <tr key={i} style={{ borderTop: "1px solid var(--line)" }}>
                  <td className="mono" style={{ padding: "9px 6px" }}>{e.roll__roll_id}</td>
                  <td className="mono" style={{ color: "var(--ink-soft)" }}>{e.frame_id}</td>
                  <td>
                    <span style={{ padding: "2px 10px", borderRadius: 999, fontSize: 12, fontWeight: 600,
                      background: e.verdict === "FAIL" ? "var(--fail-bg)" : "var(--pass-bg)",
                      color: e.verdict === "FAIL" ? "var(--fail)" : "var(--pass)" }}>
                      {e.verdict}
                    </span>
                  </td>
                  <td className="mono" style={{ color: "var(--ink-soft)" }}>{e.defect_count}</td>
                </tr>
              ))}
              {(!stats || (s.recent_events || []).length === 0) && (
                <tr><td colSpan={4} style={{ padding: 16, color: "var(--ink-faint)" }}>
                  No frames inspected yet — start the edge service.
                </td></tr>
              )}
            </tbody>
          </table>
        </section>
      </div>

      <footer style={{ marginTop: 28, textAlign: "center", fontSize: 12, color: "var(--ink-faint)" }}>
        MagicQC · Vision AI fabric inspection · data refreshes every 2s
      </footer>
    </main>
  );
}
