"use client";

import { useEffect, useRef, useState } from "react";

import { Answer } from "@/components/Answer";
import { Sources, galleryOf } from "@/components/Sources";
import { searchingLabel } from "@/lib/heartbeat";
import { readNdjson } from "@/lib/ndjson";
import { shrinkImage } from "@/lib/shrinkImage";
import { RECENT_TURNS } from "@/lib/prompt";
import type { ChatEvent, ChatTurn, Citation, SearchResult } from "@/lib/types";

interface Message {
  id: number;
  role: "user" | "assistant";
  text: string;
  imageUrl?: string; // object URL of the attached photo (user turns)
  search?: SearchResult;
  citations?: Citation[];
  searchQuery?: string | null;
  /** MCP tools called while answering ("server/tool" → status). */
  tools?: Record<string, "start" | "done" | "error">;
  error?: string;
  pending?: boolean;
  /** Seconds the search has been running, from the server's "searching" events. */
  searchingSeconds?: number;
}

const EXAMPLES = [
  "Cheap places to stay near the old town in Aachen",
  "Best beaches in Okinawa",
  "What can I eat in Kyoto?",
];

const MODE_OPTIONS: { value: "both" | "text" | "image"; icon: string; label: string }[] = [
  { value: "both", icon: "🔎", label: "Text + Images" },
  { value: "text", icon: "📝", label: "Text only" },
  { value: "image", icon: "🖼️", label: "Images only" },
];

/** One warm-up per page load (React runs effects twice in development). */
let warmedUp = false;

export default function Page() {
  const nextIdRef = useRef(1);
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [image, setImage] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [mode, setMode] = useState<"both" | "text" | "image">("both");
  const [modeMenuOpen, setModeMenuOpen] = useState(false);
  const modeMenuRef = useRef<HTMLDivElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const endRef = useRef<HTMLDivElement>(null);
  const abortRef = useRef<AbortController | null>(null);

  // Wake the search server while the visitor types; a failure only means the first question is slow.
  useEffect(() => {
    if (warmedUp) return;
    warmedUp = true;
    fetch("/api/warmup", { method: "POST" }).catch(() => {});
  }, []);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  useEffect(() => {
    function onDocClick(e: MouseEvent) {
      if (modeMenuRef.current && !modeMenuRef.current.contains(e.target as Node)) setModeMenuOpen(false);
    }
    function onKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape") setModeMenuOpen(false);
    }
    document.addEventListener("mousedown", onDocClick);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onDocClick);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, []);

  function attach(file: File | undefined | null) {
    if (!file || !file.type.startsWith("image/")) return;
    setImage(file);
    setPreview(URL.createObjectURL(file));
  }

  function clearImage() {
    setImage(null);
    setPreview(null);
    if (fileRef.current) fileRef.current.value = "";
  }

  function update(id: number, patch: Partial<Message> | ((m: Message) => Partial<Message>)) {
    setMessages((ms) => ms.map((m) => (m.id === id ? { ...m, ...(typeof patch === "function" ? patch(m) : patch) } : m)));
  }

  async function send(text = input) {
    const question = text.trim();
    if ((!question && !image) || busy) return;

    // Only the turns the server uses (it rejects > 20 turns or > 8000 chars per turn).
    const history: ChatTurn[] = messages
      .filter((m) => !m.error && !m.pending && m.text)
      .slice(-RECENT_TURNS)
      .map((m) => ({ role: m.role, content: m.text.slice(0, 8000) }));
    const userMsg: Message = { id: nextIdRef.current++, role: "user", text: question, imageUrl: preview ?? undefined };
    const botMsg: Message = { id: nextIdRef.current++, role: "assistant", text: "", pending: true };
    setMessages((ms) => [...ms, userMsg, botMsg]);
    setInput("");

    const form = new FormData();
    if (question) form.set("question", question);
    if (image) {
      const upload = await shrinkImage(image); // stay under the host's request size limit
      form.set("image", upload, upload.name);
    }
    form.set("history", JSON.stringify(history));
    form.set("mode", mode);
    setImage(null);
    setPreview(null);
    if (fileRef.current) fileRef.current.value = "";

    setBusy(true);
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    try {
      const resp = await fetch("/api/chat", { method: "POST", body: form, signal: ctrl.signal });
      if (!resp.ok || !resp.body) {
        const body = await resp.json().catch(() => ({}));
        throw new Error((body as { error?: string }).error ?? `HTTP ${resp.status}`);
      }
      for await (const ev of readNdjson<ChatEvent>(resp.body)) {
        if (ev.type === "searching") update(botMsg.id, { searchingSeconds: ev.seconds });
        else if (ev.type === "sources") update(botMsg.id, { search: ev.search, citations: ev.citations, searchQuery: ev.searchQuery });
        else if (ev.type === "delta") update(botMsg.id, (m) => ({ text: m.text + ev.text }));
        else if (ev.type === "tool") update(botMsg.id, (m) => ({ tools: { ...m.tools, [ev.name]: ev.status } }));
        else if (ev.type === "error") update(botMsg.id, { error: ev.message });
      }
    } catch (e) {
      if (!ctrl.signal.aborted) update(botMsg.id, { error: e instanceof Error ? e.message : String(e) });
    } finally {
      update(botMsg.id, { pending: false });
      setBusy(false);
      abortRef.current = null;
    }
  }

  return (
    <main
      className={dragging ? "dragging" : ""}
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        attach(e.dataTransfer.files[0]);
      }}
    >
      <header>
        <h1>Wikivoyage Chat</h1>
        <p className="muted">Ask about a destination, or attach a photo to find where it is.</p>
      </header>

      <section className="thread">
        {messages.length === 0 && (
          <div className="empty">
            {EXAMPLES.map((q) => (
              <button key={q} className="chip" onClick={() => send(q)}>
                {q}
              </button>
            ))}
          </div>
        )}
        {messages.map((m) =>
          m.role === "user" ? (
            <div key={m.id} className="msg user">
              {m.imageUrl && <img className="thumb" src={m.imageUrl} alt="attached photo" />}
              {m.text && <p>{m.text}</p>}
            </div>
          ) : (
            <div key={m.id} className="msg bot">
              {m.searchQuery && (
                <p className="muted small">
                  searched: “{m.searchQuery}”
                  {m.search?.query.place && (m.search.query.place_articles ?? 0) > 0 && <> · place: {m.search.query.place}</>}
                </p>
              )}
              {m.tools && (
                <p className="muted small">
                  tools:{" "}
                  {Object.entries(m.tools)
                    .map(([name, st]) => `${name}${st === "start" ? " …" : st === "error" ? " (failed)" : " ✓"}`)
                    .join(", ")}
                </p>
              )}
              {m.text ? <Answer text={m.text} citations={m.citations ?? []} /> : m.pending && <p className="muted">{m.search ? "Writing the answer…" : searchingLabel(m.searchingSeconds)}</p>}
              {m.error && <p className="error">{m.error}</p>}
              {/* Images-only replies have no text: say so when the gallery is empty too. */}
              {!m.pending && !m.text && !m.error && m.search && galleryOf(m.search).length === 0 && (
                <p className="muted">No matching photos found.</p>
              )}
              {/* Photos and the source list appear once the answer has finished streaming. */}
              {m.search && !m.pending && <Sources search={m.search} citations={m.citations ?? []} />}
            </div>
          ),
        )}
        <div ref={endRef} />
      </section>

      <form
        className="composer"
        onSubmit={(e) => {
          e.preventDefault();
          send();
        }}
      >
        {preview && (
          <div className="attached">
            <img src={preview} alt="photo to search with" />
            <button type="button" onClick={clearImage} aria-label="Remove photo">
              ×
            </button>
          </div>
        )}
        <div className="row">
          <div className="mode-menu" ref={modeMenuRef}>
            <button
              type="button"
              className="icon"
              onClick={() => setModeMenuOpen((o) => !o)}
              aria-haspopup="true"
              aria-expanded={modeMenuOpen}
              aria-label="Search mode"
              title={MODE_OPTIONS.find((o) => o.value === mode)?.label}
            >
              {MODE_OPTIONS.find((o) => o.value === mode)?.icon}
            </button>
            {modeMenuOpen && (
              <div className="mode-dropdown" role="menu" aria-label="Search mode">
                {MODE_OPTIONS.map((o) => (
                  <button
                    key={o.value}
                    type="button"
                    role="menuitemradio"
                    aria-checked={mode === o.value}
                    className={mode === o.value ? "active" : ""}
                    onClick={() => {
                      setMode(o.value);
                      setModeMenuOpen(false);
                    }}
                  >
                    <span className="mode-icon">{o.icon}</span>
                    <span>{o.label}</span>
                  </button>
                ))}
              </div>
            )}
          </div>
          <button type="button" className="icon" onClick={() => fileRef.current?.click()} aria-label="Attach photo" title="Attach photo">
            📷
          </button>
          <input ref={fileRef} type="file" accept="image/jpeg,image/png,image/webp,image/gif" hidden onChange={(e) => attach(e.target.files?.[0])} />
          <textarea
            value={input}
            placeholder={image ? "Ask about this photo (optional)…" : "Ask about a destination…"}
            rows={1}
            onChange={(e) => setInput(e.target.value)}
            onPaste={(e) => attach(Array.from(e.clipboardData.files).find((f) => f.type.startsWith("image/")))}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                e.preventDefault();
                send();
              }
            }}
          />
          {busy ? (
            <button type="button" onClick={() => abortRef.current?.abort()}>
              Stop
            </button>
          ) : (
            <button type="submit" disabled={!input.trim() && !image}>
              Send
            </button>
          )}
        </div>
      </form>
    </main>
  );
}
