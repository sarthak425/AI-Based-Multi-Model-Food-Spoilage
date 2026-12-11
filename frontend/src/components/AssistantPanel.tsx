import { useEffect, useState } from "react";
import { Bot, Send, ShieldCheck } from "lucide-react";
import { fetchChatStatus, sendChatQuestion } from "../services/api";
import type { ChatStatusResponse, PredictionResponse } from "../types/api";

interface AssistantPanelProps {
  prediction: PredictionResponse | null;
}

interface ChatTurn {
  role: "user" | "assistant";
  content: string;
  source?: string;
  model?: string | null;
}

const SUGGESTED_QUESTIONS = [
  "Why did the ensemble predict this stage?",
  "Explain confidence vs. Shannon uncertainty",
  "Explain individual model weights & disagreement",
  "Explain Grad-CAM++ and its limitations",
  "Explain remaining shelf-life assumptions",
];

export function AssistantPanel({ prediction }: AssistantPanelProps) {
  const [status, setStatus] = useState<ChatStatusResponse | null>(null);
  const [messages, setMessages] = useState<ChatTurn[]>([]);
  const [input, setInput] = useState<string>("");
  const [sending, setSending] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchChatStatus()
      .then((res) => setStatus(res))
      .catch(() => {
        // Optional helper badge fallback
      });
  }, []);

  const handleSend = async (rawQuestion: string) => {
    const q = rawQuestion.trim();
    if (!q || sending) return;
    setError(null);
    const nextHistory = messages.map((m) => ({ role: m.role, content: m.content }));
    setMessages((prev) => [...prev, { role: "user", content: q }]);
    setInput("");
    setSending(true);
    try {
      const resp = await sendChatQuestion({
        question: q,
        prediction_payload: prediction ? (prediction as unknown as Record<string, unknown>) : null,
        history: nextHistory,
      });
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: resp.reply,
          source: resp.source,
          model: resp.model,
        },
      ]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Assistant request failed.");
    } finally {
      setSending(false);
    }
  };

  return (
    <section className="card" aria-label="Grounded AI Explanation Chatbot">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.5rem" }}>
        <h3 className="card-title" style={{ marginBottom: 0 }}>
          <Bot size={18} />
          AI Spoilage Explanation Chatbot (Grounded Ollama / Offline Explainer)
        </h3>
        <span className={`tag-pill ${status?.ollama?.reachable ? "" : "placeholder"}`}>
          <ShieldCheck size={12} style={{ verticalAlign: "text-bottom", marginRight: 4 }} />
          {status?.ollama?.reachable
            ? `Ollama Online (${status.default_model})`
            : "Grounded Offline Explainer (Ollama Not Running)"}
        </span>
      </div>

      <p style={{ fontSize: "0.82rem", color: "var(--text-muted)", margin: "0.45rem 0 0.75rem" }}>
        Ask questions about this image&apos;s ensemble weights, uncertainty entropy, Grad-CAM++, or
        RSL assumptions. CNNs remain strictly responsible for predictions — this assistant never
        fabricates scores or food-safety claims.
      </p>

      <div className="preset-row" style={{ marginBottom: "0.75rem" }}>
        {SUGGESTED_QUESTIONS.map((q) => (
          <button
            key={q}
            type="button"
            className="chip-btn"
            disabled={sending}
            onClick={() => void handleSend(q)}
          >
            {q}
          </button>
        ))}
      </div>

      {messages.length > 0 && (
        <div
          style={{
            display: "flex",
            flexDirection: "column",
            gap: "0.6rem",
            maxHeight: 280,
            overflowY: "auto",
            padding: "0.75rem",
            marginBottom: "0.75rem",
            background: "var(--surface-subtle)",
            border: "1px solid var(--border)",
            borderRadius: 10,
          }}
        >
          {messages.map((m, i) => (
            <div
              key={i}
              style={{
                alignSelf: m.role === "user" ? "flex-end" : "stretch",
                maxWidth: m.role === "user" ? "82%" : "100%",
                background: m.role === "user" ? "var(--accent)" : "var(--surface)",
                color: m.role === "user" ? "#fff" : "var(--text)",
                border: m.role === "user" ? "none" : "1px solid var(--border)",
                borderRadius: 9,
                padding: "0.6rem 0.8rem",
                fontSize: "0.84rem",
                whiteSpace: "pre-wrap",
              }}
            >
              {m.role === "assistant" && m.source && (
                <div style={{ fontSize: "0.72rem", color: "var(--text-muted)", marginBottom: 4, fontWeight: 600 }}>
                  {m.source === "ollama_local" ? `Ollama (${m.model})` : "Verified Backend Explainer"}
                </div>
              )}
              {m.content}
            </div>
          ))}
        </div>
      )}

      {error && (
        <div className="banner danger" style={{ marginBottom: "0.75rem" }}>
          <span>{error}</span>
        </div>
      )}

      <form
        onSubmit={(e) => {
          e.preventDefault();
          void handleSend(input);
        }}
        style={{ display: "flex", gap: "0.55rem", alignItems: "center" }}
      >
        <input
          type="text"
          className="field-input"
          aria-label="Ask the grounded food spoilage assistant"
          placeholder={
            prediction
              ? `Ask about ${prediction.filename} (Stage ${prediction.predicted_stage}, uncertainty, Grad-CAM++, RSL)...`
              : "Ask about the multi-model architecture or analyze an image first..."
          }
          value={input}
          onChange={(e) => setInput(e.target.value)}
          style={{ flex: 1 }}
        />
        <button
          type="submit"
          className="secondary-btn"
          disabled={!input.trim() || sending}
        >
          <Send size={14} />
          {sending ? "Sending..." : "Ask"}
        </button>
      </form>
    </section>
  );
}
