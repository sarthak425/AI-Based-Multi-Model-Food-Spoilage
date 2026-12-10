import {
  Award,
  BookOpen,
  Code2,
  Cpu,
  Database,
  ExternalLink,
  GraduationCap,
  Mail,
  ShieldAlert,
  Users,
} from "lucide-react";
import { PROJECT_CREDITS } from "../data/credits";

export function CreditsPage() {
  const {
    projectTitle,
    projectSubtitle,
    version,
    repositoryUrl,
    teamMembers,
    mentor,
    architectures,
    methodologyReferences,
    datasetCredits,
    techStack,
    ethicsNotice,
  } = PROJECT_CREDITS;

  const hasPlaceholders =
    Boolean(mentor.isPlaceholder) || teamMembers.some((m) => Boolean(m.isPlaceholder));

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1.35rem" }}>
      {/* Hero Banner */}
      <section className="credits-hero">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: "1rem", flexWrap: "wrap" }}>
          <div>
            <div style={{ fontSize: "0.78rem", textTransform: "uppercase", letterSpacing: "0.08em", opacity: 0.85, marginBottom: "0.35rem" }}>
              Project Credits &amp; Research Attribution · {version}
            </div>
            <h1>{projectTitle}</h1>
            <p>{projectSubtitle}</p>
          </div>
          <a
            href={repositoryUrl}
            target="_blank"
            rel="noreferrer"
            style={{
              background: "rgba(255,255,255,0.14)",
              color: "#fff",
              border: "1px solid rgba(255,255,255,0.3)",
              padding: "0.5rem 0.85rem",
              borderRadius: 9,
              fontSize: "0.82rem",
              fontWeight: 600,
              display: "inline-flex",
              alignItems: "center",
              gap: "0.4rem",
            }}
          >
            <ExternalLink size={15} />
            Repository Link
          </a>
        </div>
      </section>

      {hasPlaceholders && (
        <div className="banner warn" style={{ marginBottom: 0 }}>
          <Award size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <strong>Editable Credits Configuration:</strong> Team member names, roll numbers, faculty
            guide, and institution currently use clearly marked placeholders. Update{" "}
            <code>frontend/src/data/credits.ts</code> to customize these details before presentation.
          </div>
        </div>
      )}

      {/* Team Members */}
      <section className="card">
        <h2 className="card-title">
          <Users size={18} />
          Project Team &amp; Contributors
        </h2>
        <div className="grid-3">
          {teamMembers.map((member) => (
            <article
              key={`${member.name}-${member.identifier}`}
              style={{
                border: "1px solid var(--border)",
                borderRadius: 10,
                padding: "1rem",
                background: "var(--surface-subtle)",
                display: "flex",
                flexDirection: "column",
                justifyContent: "space-between",
                gap: "0.75rem",
              }}
            >
              <div>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.5rem", marginBottom: "0.35rem" }}>
                  <span className="mono" style={{ fontSize: "0.76rem", color: "var(--text-muted)" }}>
                    {member.identifier}
                  </span>
                  {member.isPlaceholder && <span className="tag-pill placeholder">Placeholder</span>}
                </div>
                <h3 style={{ margin: "0 0 0.2rem", fontSize: "1.02rem" }}>{member.name}</h3>
                <div style={{ fontSize: "0.84rem", fontWeight: 600, color: "var(--accent)", marginBottom: "0.6rem" }}>
                  {member.role}
                </div>
                <ul style={{ margin: 0, paddingLeft: "1.1rem", fontSize: "0.83rem", color: "var(--text-muted)" }}>
                  {member.contributions.map((item) => (
                    <li key={item} style={{ marginBottom: "0.25rem" }}>
                      {item}
                    </li>
                  ))}
                </ul>
              </div>

              <div style={{ display: "flex", gap: "0.75rem", fontSize: "0.8rem", borderTop: "1px solid var(--border)", paddingTop: "0.6rem" }}>
                {member.email && (
                  <a href={`mailto:${member.email}`} style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                    <Mail size={13} />
                    Email
                  </a>
                )}
                {member.githubUrl && (
                  <a href={member.githubUrl} target="_blank" rel="noreferrer" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                    <ExternalLink size={13} />
                    GitHub
                  </a>
                )}
              </div>
            </article>
          ))}
        </div>
      </section>

      {/* Academic Supervision */}
      <section className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.5rem" }}>
          <h2 className="card-title" style={{ marginBottom: 0 }}>
            <GraduationCap size={18} />
            Academic Supervision &amp; Institution
          </h2>
          {mentor.isPlaceholder && <span className="tag-pill placeholder">Placeholder</span>}
        </div>
        <div className="kpi-grid">
          <div className="kpi-box">
            <div className="kpi-label">Project Guide / Mentor</div>
            <div style={{ fontWeight: 700, marginTop: 4 }}>{mentor.name}</div>
            <div style={{ fontSize: "0.83rem", color: "var(--text-muted)" }}>{mentor.designation}</div>
          </div>
          <div className="kpi-box">
            <div className="kpi-label">Department</div>
            <div style={{ fontWeight: 700, marginTop: 4 }}>{mentor.department}</div>
            <div style={{ fontSize: "0.83rem", color: "var(--text-muted)" }}>{mentor.academicTerm}</div>
          </div>
          <div className="kpi-box">
            <div className="kpi-label">Institution</div>
            <div style={{ fontWeight: 700, marginTop: 4 }}>{mentor.institution}</div>
          </div>
        </div>
      </section>

      {/* Architectures & Equations */}
      <div className="grid-2">
        <section className="card">
          <h2 className="card-title">
            <Cpu size={18} />
            CNN Backbone Acknowledgments
          </h2>
          <div style={{ display: "flex", flexDirection: "column", gap: "0.8rem" }}>
            {architectures.map((arch) => (
              <div
                key={arch.name}
                style={{
                  border: "1px solid var(--border)",
                  borderRadius: 9,
                  padding: "0.8rem",
                  background: "var(--surface-subtle)",
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", gap: "0.5rem", flexWrap: "wrap" }}>
                  <strong className="mono">{arch.name}</strong>
                  <span className="tag-pill">{arch.reference}</span>
                </div>
                <div style={{ fontSize: "0.84rem", marginTop: "0.3rem" }}>{arch.roleInEnsemble}</div>
                <div style={{ fontSize: "0.78rem", color: "var(--text-muted)", marginTop: "0.2rem" }}>
                  {arch.details}
                </div>
              </div>
            ))}
          </div>
        </section>

        <section className="card">
          <h2 className="card-title">
            <BookOpen size={18} />
            Mathematical &amp; Algorithmic References
          </h2>
          <div style={{ display: "flex", flexDirection: "column", gap: "0.8rem" }}>
            {methodologyReferences.map((ref) => (
              <div
                key={ref.title}
                style={{
                  border: "1px solid var(--border)",
                  borderRadius: 9,
                  padding: "0.8rem",
                  background: "var(--surface-subtle)",
                }}
              >
                <div style={{ fontWeight: 700, fontSize: "0.9rem" }}>{ref.title}</div>
                <div style={{ fontSize: "0.78rem", color: "var(--accent)", fontWeight: 600 }}>
                  {ref.citation}
                </div>
                <div className="mono" style={{ fontSize: "0.76rem", color: "var(--text-muted)", marginTop: "0.35rem" }}>
                  {ref.equationNote}
                </div>
              </div>
            ))}
          </div>
        </section>
      </div>

      {/* Dataset Licenses & Open-Source Stack */}
      <div className="grid-2">
        <section className="card">
          <h2 className="card-title">
            <Database size={18} />
            Referenced Dataset &amp; License Credits
          </h2>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Dataset</th>
                  <th>License</th>
                  <th>Protocol Note</th>
                </tr>
              </thead>
              <tbody>
                {datasetCredits.map((ds) => (
                  <tr key={ds.name}>
                    <td style={{ fontWeight: 600 }}>{ds.name}</td>
                    <td>
                      <span className="tag-pill">{ds.license}</span>
                    </td>
                    <td style={{ fontSize: "0.8rem", color: "var(--text-muted)" }}>{ds.usageNote}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section className="card">
          <h2 className="card-title">
            <Code2 size={18} />
            Open-Source Software Stack
          </h2>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Library</th>
                  <th>License</th>
                  <th>Role</th>
                </tr>
              </thead>
              <tbody>
                {techStack.map((lib) => (
                  <tr key={lib.name}>
                    <td style={{ fontWeight: 600 }}>{lib.name}</td>
                    <td>
                      <span className="tag-pill">{lib.license}</span>
                    </td>
                    <td style={{ fontSize: "0.8rem", color: "var(--text-muted)" }}>{lib.purpose}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>

      {/* Ethics & Safety Notice */}
      <section className="banner info" style={{ marginBottom: 0 }}>
        <ShieldAlert size={19} style={{ flexShrink: 0, marginTop: 2 }} />
        <div>
          <strong>Ethical &amp; Scientific Scope Attribution:</strong> {ethicsNotice}
        </div>
      </section>
    </div>
  );
}
