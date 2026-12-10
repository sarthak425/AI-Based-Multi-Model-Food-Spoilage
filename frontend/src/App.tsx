import { useEffect, useState } from "react";
import { Navbar, type AppTab } from "./components/Navbar";
import { AnalyzerPage } from "./pages/AnalyzerPage";
import { BatchPage } from "./pages/BatchPage";
import { CreditsPage } from "./pages/CreditsPage";
import { DatasetDashboardPage } from "./pages/DatasetDashboardPage";
import { EvaluationPage } from "./pages/EvaluationPage";
import { HistoryPage } from "./pages/HistoryPage";
import { fetchEvaluation, fetchHealth } from "./services/api";
import type { EvaluationResponse, HealthResponse } from "./types/api";
import { loadPredictionHistory } from "./utils/historyStorage";

export default function App() {
  const [activeTab, setActiveTab] = useState<AppTab>("analyzer");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [evalData, setEvalData] = useState<EvaluationResponse | null>(null);
  const [evalError, setEvalError] = useState<string | null>(null);
  const [historyCount, setHistoryCount] = useState<number>(() => loadPredictionHistory().length);

  const syncHistoryCount = () => {
    setHistoryCount(loadPredictionHistory().length);
  };

  const loadStatus = async () => {
    try {
      const h = await fetchHealth();
      setHealth(h);
      setHealthError(null);
    } catch (err) {
      setHealthError(err instanceof Error ? err.message : "Failed to reach API.");
    }

    try {
      const ev = await fetchEvaluation();
      setEvalData(ev);
      setEvalError(null);
    } catch (err) {
      setEvalError(err instanceof Error ? err.message : "Failed to load evaluation.");
    }
  };

  useEffect(() => {
    void loadStatus();
  }, []);

  return (
    <div className="app-shell">
      <Navbar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        health={health}
        healthError={healthError}
        historyCount={historyCount}
      />

      <main className="main-content">
        {activeTab === "analyzer" && (
          <AnalyzerPage
            health={health}
            healthError={healthError}
            onRetryHealth={() => void loadStatus()}
            onHistoryUpdated={syncHistoryCount}
          />
        )}
        {activeTab === "batch" && <BatchPage health={health} />}
        {activeTab === "history" && <HistoryPage onHistoryChanged={syncHistoryCount} />}
        {activeTab === "evaluation" && (
          <EvaluationPage health={health} evalData={evalData} evalError={evalError} />
        )}
        {activeTab === "dataset" && <DatasetDashboardPage />}
        {activeTab === "credits" && <CreditsPage />}
      </main>

      <footer className="footer">
        <div className="footer-inner">
          <span>
            AI-Based Multi-Model Food Spoilage Detection · v0.2.0 · EfficientNetB0 + MobileNetV2 + DenseNet121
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
