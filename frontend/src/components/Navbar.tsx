import {
  Award,
  BarChart3,
  ClipboardCheck,
  History,
  Layers,
  Leaf,
  Microscope,
} from "lucide-react";
import type { HealthResponse } from "../types/api";

export type AppTab = "analyzer" | "batch" | "history" | "evaluation" | "dataset" | "credits";

interface NavbarProps {
  activeTab: AppTab;
  onSelectTab: (tab: AppTab) => void;
  health: HealthResponse | null;
  healthError: string | null;
  historyCount?: number;
}

export function Navbar({
  activeTab,
  onSelectTab,
  health,
  healthError,
  historyCount = 0,
}: NavbarProps) {
  let statusText = "Checking API...";
  let dotClass = "off";

  if (healthError) {
    statusText = "Backend Offline";
    dotClass = "off";
  } else if (health) {
    if (health.models_trained) {
      const calLabel = health.calibrated ? " · Calibrated" : "";
      statusText = `Trained Models (${health.device}${calLabel})`;
      dotClass = "ok";
    } else if (health.models_loaded && health.model_mode === "untrained_demo") {
      statusText = `Untrained Demo (${health.device})`;
      dotClass = "demo";
    } else {
      statusText = `No Checkpoints (${health.device})`;
      dotClass = "off";
    }
  }

  return (
    <header className="navbar">
      <div className="navbar-inner">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">
            <Leaf size={20} />
          </div>
          <div>
            <div className="brand-title">SpoilSense Ensemble · v0.2.0</div>
            <div className="brand-sub">Software-Only RGB Spoilage &amp; Uncertainty Lab</div>
          </div>
        </div>

        <nav className="nav-tabs" aria-label="Primary navigation">
          <button
            type="button"
            className={`nav-tab ${activeTab === "analyzer" ? "active" : ""}`}
            onClick={() => onSelectTab("analyzer")}
            aria-current={activeTab === "analyzer" ? "page" : undefined}
          >
            <Microscope size={15} />
            Analyzer
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === "batch" ? "active" : ""}`}
            onClick={() => onSelectTab("batch")}
            aria-current={activeTab === "batch" ? "page" : undefined}
          >
            <Layers size={15} />
            Batch
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === "history" ? "active" : ""}`}
            onClick={() => onSelectTab("history")}
            aria-current={activeTab === "history" ? "page" : undefined}
          >
            <History size={15} />
            History{historyCount > 0 ? ` (${historyCount})` : ""}
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === "evaluation" ? "active" : ""}`}
            onClick={() => onSelectTab("evaluation")}
            aria-current={activeTab === "evaluation" ? "page" : undefined}
          >
            <BarChart3 size={15} />
            Evaluation &amp; Models
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === "dataset" ? "active" : ""}`}
            onClick={() => onSelectTab("dataset")}
            aria-current={activeTab === "dataset" ? "page" : undefined}
          >
            <ClipboardCheck size={15} />
            Dataset &amp; Review
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === "credits" ? "active" : ""}`}
            onClick={() => onSelectTab("credits")}
            aria-current={activeTab === "credits" ? "page" : undefined}
          >
            <Award size={15} />
            Credits
          </button>
        </nav>

        <div className="status-pill" aria-live="polite" title={healthError ?? "Backend status"}>
          <span className={`status-dot ${dotClass}`} />
          <span>{statusText}</span>
        </div>
      </div>
    </header>
  );
}
