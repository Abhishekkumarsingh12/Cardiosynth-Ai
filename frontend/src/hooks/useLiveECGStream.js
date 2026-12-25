import { useEffect, useMemo, useRef, useState } from "react";

/**
 * Maintains a sliding-window buffer fed by the backend WebSocket stream.
 *
 * Backend: ws://<host>/api/ecg/live?token=...&analysis_id=...&chunk_size=...&tick_ms=...
 */
export function useLiveECGStream({
  token,
  analysisId,
  mode = "analysis",
  condition = "",
  windowSize = 520,
  chunkSize = 24,
  tickMs = 40,
  loop = true,
  enabled = false,
}) {
  const [status, setStatus] = useState("idle"); // idle | connecting | live | error | closed
  const [error, setError] = useState("");
  const [meta, setMeta] = useState(null);
  const [waveform, setWaveform] = useState([]);
  const lastChunkAtRef = useRef(0);
  const wsRef = useRef(null);

  const canConnect = enabled && !!token && (mode !== "analysis" || !!analysisId);

  const url = useMemo(() => {
    if (!canConnect) return "";
    const base = import.meta.env.VITE_BACKEND_WS_URL || import.meta.env.VITE_API_URL || window.location.origin;
    const u = new URL("/api/ecg/live", base);
    u.protocol = u.protocol === "https:" || u.protocol === "wss:" ? "wss:" : "ws:";
    u.searchParams.set("token", token);
    if (mode === "analysis") u.searchParams.set("analysis_id", String(analysisId));
    u.searchParams.set("mode", mode);
    if (condition) u.searchParams.set("condition", condition);
    u.searchParams.set("chunk_size", String(chunkSize));
    u.searchParams.set("tick_ms", String(tickMs));
    u.searchParams.set("loop", loop ? "true" : "false");
    return u.toString();
  }, [canConnect, token, mode, condition, analysisId, chunkSize, tickMs, loop]);

  useEffect(() => {
    if (!canConnect || !url) {
      setStatus("idle");
      setError("");
      setMeta(null);
      setWaveform([]);
      lastChunkAtRef.current = 0;
      return undefined;
    }

    setStatus("connecting");
    setError("");
    setMeta(null);
    setWaveform([]);
    lastChunkAtRef.current = 0;

    const ws = new WebSocket(url);
    wsRef.current = ws;

    ws.onopen = () => {
      setStatus("live");
    };
    ws.onerror = () => {
      setStatus("error");
      setError("WebSocket connection error.");
    };
    ws.onclose = (ev) => {
      setStatus((previous) => previous === "error" ? previous : "closed");
    };
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg?.type === "meta") {
          setMeta(msg);
          return;
        }
        if (msg?.type === "error") {
          setStatus("error");
          setError(msg.message || "Stream error.");
          return;
        }
        // Accept both backend payload styles:
        // - new contract: { chunk: [...] }
        // - legacy: { type: "chunk", samples: [...] }
        const chunk = Array.isArray(msg?.chunk) ? msg.chunk : Array.isArray(msg?.samples) ? msg.samples : null;
        if (chunk) {
          const cleaned = chunk
            .map((v) => Number(v))
            .filter((v) => Number.isFinite(v));
          if (cleaned.length === 0) return;
          lastChunkAtRef.current = Date.now();
          const W = Math.max(16, Number(windowSize) || 520);
          setWaveform((prev) => {
            const updated = prev.concat(cleaned);
            return updated.length > W ? updated.slice(updated.length - W) : updated;
          });
        }
      } catch {
        // ignore
      }
    };

    return () => {
      ws.onopen = ws.onerror = ws.onclose = ws.onmessage = null;
      try {
        ws.close();
      } catch {
        // ignore
      }
      wsRef.current = null;
    };
  }, [canConnect, url, windowSize]);

  // Never synthesize an unlabelled waveform for a stored recording.
  // The server has an explicit, labelled synthetic_demo mode.
  return { status, error, meta, series: waveform };
}

