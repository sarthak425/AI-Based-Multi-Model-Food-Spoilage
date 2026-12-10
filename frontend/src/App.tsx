import { useEffect, useState } from "react";
import { Navbar, type AppTab } from "./components/Navbar";
import { AnalyzerPage } from "./pages/AnalyzerPage";
import { CreditsPage } from "./pages/CreditsPage";
import { EvaluationPage } from "./pages/EvaluationPage";
import { fetchEvaluation, fetchHealth } from "./services/api";
import type { EvaluationResponse, HealthResponse } from "./types/api";

export default function App() {
  const [activeTab, setActiveTab] = useState<AppTab>("analyzer");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [evalData, setEvalData] = useState<EvaluationResponse | null>(null);
  const [evalError, setEvalError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;

    const loadStatus = async () => {
      try {
        const h = await fetchHealth();
        if (!cancelled) {
          setHealth(h);
          setHealthError(null);
        }
      } catch (err) {
        if (!cancelled) {
          setHealthError(err instanceof Error ? err.message : "Failed to reach API.");
        }
      }

      try {
        const ev = await fetchEvaluation();
        if (!cancelled) {
          setEvalData(ev);
          setEvalError(null);
        }
      } catch (err) {
        if (!cancelled) {
          setEvalError(err instanceof Error ? err.message : "Failed to load evaluation.");
        }
      }
    };

    void loadStatus();
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <div className="app-shell">
      <Navbar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        health={health}
        healthError={healthError}
      />

      <main className="main-content">
        {activeTab === "analyzer" && <AnalyzerPage health={health} healthError={healthError} />}
        {activeTab === "evaluation" && (
          <EvaluationPage health={health} evalData={evalData} evalError={evalError} />
        )}
        {activeTab === "credits" && <CreditsPage />}
      </main>

      <footer className="footer">
        <div className="footer-inner">
          <span>
            AI-Based Multi-Model Food Spoilage Detection · EfficientNetB0 + MobileNetV2 + DenseNet121
          </span>
          <button
            type="button"
            onClick={() => setActiveTab("credits")}
            style={{
              background: "none",
              border: "none",
              padding: 0,
              color: "var(--accent)",
              font: "inherit",
              fontWeight: 600,
              cursor: "pointer",
            }}
          >
            View Project Credits &amp; Attributions →
          </button>
        </div>
      </footer>
    </div>
  );
}
