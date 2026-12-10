import { Award, BarChart3, Leaf, Microscope } from "lucide-react";
import type { HealthResponse } from "../types/api";

export type AppTab = "analyzer" | "evaluation" | "credits";

interface NavbarProps {
  activeTab: AppTab;
  onSelectTab: (tab: AppTab) => void;
  health: HealthResponse | null;
  healthError: string | null;
}

export function Navbar({ activeTab, onSelectTab, health, healthError }: NavbarProps) {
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
            <div className="brand-title">SpoilSense Ensemble</div>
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
            <Microscope size={16} />
            Analyzer
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === "evaluation" ? "active" : ""}`}
            onClick={() => onSelectTab("evaluation")}
            aria-current={activeTab === "evaluation" ? "page" : undefined}
          >
            <BarChart3 size={16} />
            Evaluation &amp; Models
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === "credits" ? "active" : ""}`}
            onClick={() => onSelectTab("credits")}
            aria-current={activeTab === "credits" ? "page" : undefined}
          >
            <Award size={16} />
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
