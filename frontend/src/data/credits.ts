/**
 * EDITABLE PROJECT CREDITS & RESEARCH ATTRIBUTION CONFIGURATION
 * ---------------------------------------------------------------------------
 * Update the placeholder values below with your team members, faculty guide,
 * roll numbers, department, institution, and repository details.
 */

export interface TeamMember {
  name: string;
  role: string;
  identifier: string;
  contributions: string[];
  email?: string;
  githubUrl?: string;
  isPlaceholder?: boolean;
}

export interface MentorCredit {
  name: string;
  designation: string;
  department: string;
  institution: string;
  academicTerm: string;
  isPlaceholder?: boolean;
}

export interface ArchitectureCredit {
  name: string;
  roleInEnsemble: string;
  reference: string;
  details: string;
}

export interface DatasetCredit {
  name: string;
  license: string;
  usageNote: string;
  url: string;
}

export interface TechStackCredit {
  name: string;
  category: string;
  license: string;
  purpose: string;
}

export interface ProjectCreditsConfig {
  projectTitle: string;
  projectSubtitle: string;
  version: string;
  repositoryUrl: string;
  teamMembers: TeamMember[];
  mentor: MentorCredit;
  architectures: ArchitectureCredit[];
  methodologyReferences: { title: string; citation: string; equationNote: string }[];
  datasetCredits: DatasetCredit[];
  techStack: TechStackCredit[];
  ethicsNotice: string;
}

export const PROJECT_CREDITS: ProjectCreditsConfig = {
  projectTitle: "AI-Based Multi-Model Food Spoilage Detection",
  projectSubtitle:
    "An Uncertainty-Aware Ensemble Framework with Explainable Localization and Shelf-Life Estimation",
  version: "v0.1.0",
  repositoryUrl: "https://github.com/sarthak425/AI-Based-Multi-Model-Food-Spoilage",

  // Replace these placeholder entries with your actual project team members:
  teamMembers: [
    {
      name: "[PLACEHOLDER: Student Name 1]",
      role: "Lead Deep Learning & Ensemble Architect",
      identifier: "[Roll No. / PRN 1]",
      contributions: [
        "EfficientNetB0, MobileNetV2, and DenseNet121 multi-backbone pipeline",
        "Inverse-entropy dynamic confidence fusion & calibration evaluation",
      ],
      email: "[student1@institution.edu]",
      githubUrl: "https://github.com/placeholder-member-1",
      isPlaceholder: true,
    },
    {
      name: "[PLACEHOLDER: Student Name 2]",
      role: "Explainability, Shelf-Life & Full-Stack Engineer",
      identifier: "[Roll No. / PRN 2]",
      contributions: [
        "Grad-CAM++ localization & Deletion/Insertion faithfulness verification",
        "Q10 temperature-aware RSL estimation, FastAPI service, and React UI",
      ],
      email: "[student2@institution.edu]",
      githubUrl: "https://github.com/placeholder-member-2",
      isPlaceholder: true,
    },
    {
      name: "[PLACEHOLDER: Student Name 3 (Optional)]",
      role: "Dataset Curation & Verification Engineer",
      identifier: "[Roll No. / PRN 3]",
      contributions: [
        "Four-stage freshness labeling protocol & SHA-256/dHash deduplication",
        "Leakage-free 70/15/15 grouped splitting & pytest verification suite",
      ],
      email: "[student3@institution.edu]",
      isPlaceholder: true,
    },
  ],

  // Replace with your project guide, department, and college/university:
  mentor: {
    name: "[PLACEHOLDER: Prof. / Dr. Faculty Guide Name]",
    designation: "[Designation, e.g., Assistant Professor]",
    department: "Department of Master of Computer Applications (MCA)",
    institution: "[PLACEHOLDER: College / University Name]",
    academicTerm: "[Academic Year, e.g., SY MCA 2026–2027]",
    isPlaceholder: true,
  },

  architectures: [
    {
      name: "EfficientNetB0",
      roleInEnsemble: "Texture, color variation & surface degradation extraction",
      reference: "Tan & Le, ICML 2019 (torchvision IMAGENET1K_V1)",
      details: "4,012,672 parameters (1280-D features, Dropout 0.35 -> 4-stage linear head)",
    },
    {
      name: "MobileNetV2",
      roleInEnsemble: "Lightweight structural features & boundary/edge detection",
      reference: "Sandler et al., CVPR 2018 (torchvision IMAGENET1K_V1)",
      details: "2,228,996 parameters (1280-D features, Dropout 0.35 -> 4-stage linear head)",
    },
    {
      name: "DenseNet121",
      roleInEnsemble: "Dense feature reuse for fine-grained spoilage patterns",
      reference: "Huang et al., CVPR 2017 (torchvision IMAGENET1K_V1)",
      details: "6,957,956 parameters (1024-D non-inplace post-ReLU features, Dropout 0.35)",
    },
  ],

  methodologyReferences: [
    {
      title: "Shannon Predictive Entropy & Dynamic Confidence Weighting",
      citation: "Shannon (1948) & Proposed Uncertainty-Aware Ensemble",
      equationNote:
        "H(P_i) = -sum(p_ik log2 p_ik), W_i = [1/(H(P_i)+1e-6)] / sum_j [1/(H(P_j)+1e-6)]",
    },
    {
      title: "Grad-CAM++ Visual Localization",
      citation: "Chattopadhay et al., IEEE WACV 2018",
      equationNote:
        "Higher-order pixel-wise gradient weighting over 7x7 conv maps + W_i ensemble overlay",
    },
    {
      title: "Temperature-Aware Remaining Shelf-Life (Q10 Kinetics)",
      citation: "First-Order Q10 Biological Degradation Model",
      equationNote:
        "RSL = RSL_base(S_pred) * (1 - p_spoil) * 2.1^((4 - T_amb) / 10)",
    },
  ],

  datasetCredits: [
    {
      name: "FruQ-DB (Fruit Quality Database)",
      license: "CC BY 4.0",
      usageNote:
        "Referenced multi-fruit time-lapse benchmark (3 native tiers; requires Stage 1/2 sub-grading & video-group split).",
      url: "https://zenodo.org",
    },
    {
      name: "AgriFreshNET Freshness & Shelf-Life Dataset",
      license: "CC BY 4.0",
      usageNote:
        "Referenced produce benchmark with post-harvest shelf-life day metadata (Mendeley Data).",
      url: "https://data.mendeley.com",
    },
    {
      name: "Banana Ripening Longitudinal Datasets",
      license: "CC BY 4.0",
      usageNote:
        "Referenced longitudinal specimen-tracked benchmarks requiring specimen-level group splitting.",
      url: "https://data.mendeley.com",
    },
  ],

  techStack: [
    {
      name: "PyTorch & torchvision",
      category: "Deep Learning",
      license: "BSD-3-Clause",
      purpose: "Backbone training, float32 entropy fusion, Grad-CAM++ autograd",
    },
    {
      name: "FastAPI & Uvicorn",
      category: "Inference API",
      license: "MIT / BSD",
      purpose: "Typed REST bridge serving live model inference & evaluation reports",
    },
    {
      name: "React, TypeScript & Vite",
      category: "Frontend UI",
      license: "MIT",
      purpose: "Interactive Spoilage Analyzer, Evaluation Dashboard & Credits App",
    },
    {
      name: "OpenCV, Pillow & scikit-learn",
      category: "Vision & Metrics",
      license: "Apache-2.0 / HPND / BSD",
      purpose: "Heatmap overlays, image decoding, Macro-F1, ROC-AUC & calibration",
    },
    {
      name: "Lucide React",
      category: "Icons",
      license: "ISC",
      purpose: "Interface iconography",
    },
  ],

  ethicsNotice:
    "Scientific & Safety Boundary: Visual RGB spoilage classification is a quality-grading and decision-support research framework. It cannot detect microscopic foodborne pathogens (Salmonella, E. coli, Listeria) or invisible toxins and must never replace microbiological testing or food safety certification.",
};
