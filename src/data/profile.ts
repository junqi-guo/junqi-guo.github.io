export interface EducationEntry {
  id: string;
  degree: string;
  institution: string;
  location: string;
  institutionNote?: string;
  period: string;
}

export interface AcademicAppointment {
  id: string;
  title: string;
  department: string;
  institution: string;
  period: string;
}

export interface InstitutionalMetric {
  id: string;
  value: string;
  label: string;
}

export interface TechnicalSkillGroup {
  id: string;
  category: string;
  details: string;
}

export interface AcademicProfile {
  fullName: string;
  displayName: string;
  subtitle: string;
  specialties: string[];
  location: string;
  email: string;
  avatarPath: string;
  cvPath: string;
  summaryPoints: string[];
  researchInterests: string[];
  metrics: InstitutionalMetric[];
  education: EducationEntry[];
  appointments: AcademicAppointment[];
  technicalSkills: TechnicalSkillGroup[];
  referencesNote: string;
}

export const profile: AcademicProfile = {
  fullName: "Junqi Guo",
  displayName: "Junqi Guo, Ph.D.",
  subtitle:
    "Professor of Artificial Intelligence · Academic Leader · AI in Education Researcher",
  specialties: [
    "Artificial Intelligence in Education (AIED)",
    "Intelligent Information Processing",
    "Educational Large Language Models",
    "Wearable Sensing & Learning Analytics",
  ],
  location: "Ontario, Canada",
  email: "guojunqi.aiedu@gmail.com",
  avatarPath: "/avatar.jpg",
  cvPath: "/Junqi_Guo_Academic_CV.pdf",
  summaryPoints: [
    "Served in the Faculty of Artificial Intelligence at Beijing Normal University (2010–2025), one of China's leading universities in teacher education and educational innovation, with strong international influence in AI-enabled education and smart learning research (ranked 247th in the 2026 QS World University Rankings).",
    "Professor in artificial intelligence, signal and information processing, and AI in Education, with extensive experience in university teaching, curriculum development, research, academic administration, student advising and development, and AI-enabled education innovation.",
    "Research focuses on Artificial Intelligence in Education (AIED), particularly AI-enabled teaching and learning assessment and multimodal educational data mining; as well as Intelligent Sensing and Signal Processing, with an emphasis on wearable intelligent sensing, physiological signal analysis, and their applications in learning analytics, physical fitness evaluation, and smart health monitoring.",
    "Published more than 50 peer-reviewed academic papers in international journals and conferences, including multiple SCI-indexed journal articles. Principal investigator or core participant in national, municipal, university-level, and industry-funded research projects, including projects funded by the National Natural Science Foundation of China (NSFC) and collaborative research projects with leading industry partners.",
  ],
  researchInterests: [
    "Educational large language models (LLMs) for guided tutoring and curriculum-aligned assessment",
    "AI literacy and coding agents in secondary STEM education, including AP/IB mathematics, computer science and physics",
    "Computer vision, artificial intelligence in education (AIED) and multimodal learning analytics for teaching assessment",
    "Wearable sensing and physiological signal analysis for activity recognition and health monitoring",
    "Advanced signal processing and next-generation communication technologies",
    "Internet of Things (IoT) applications in education",
  ],
  metrics: [
    {
      id: "tenure",
      value: "15 Years",
      label:
        "Faculty & Academic Leadership at Beijing Normal University (2010–2025)",
    },
    {
      id: "publications",
      value: "50+ Papers",
      label: "Peer-Reviewed SCI & EI Journal and Conference Publications",
    },
    {
      id: "teaching",
      value: "200+ Hrs/Yr",
      label:
        "University Teaching & Provincial First Prize in Teaching Achievement",
    },
    {
      id: "programs",
      value: "3 New Programs",
      label:
        "Undergraduate Majors Founded & Accredited (AI, Data Science & Big Data)",
    },
  ],
  education: [
    {
      id: "phd-pku",
      degree: "Ph.D. in Information and Communication Engineering",
      institution: "Peking University",
      location: "China",
      institutionNote: "Ranked 14th in the 2026 QS World University Rankings",
      period: "2004–2010",
    },
    {
      id: "beng-xidian",
      degree: "Bachelor of Engineering in Communication Engineering",
      institution: "Xidian University",
      location: "China",
      period: "2000–2004",
    },
  ],
  appointments: [
    {
      id: "bnu-prof",
      title: "Professor",
      department: "Faculty of Artificial Intelligence",
      institution: "Beijing Normal University",
      period: "2022–2025",
    },
    {
      id: "bnu-assoc-fai",
      title: "Associate Professor",
      department: "Faculty of Artificial Intelligence",
      institution: "Beijing Normal University",
      period: "2019–2022",
    },
    {
      id: "bnu-assoc-sist",
      title: "Associate Professor",
      department: "School of Information Science and Technology",
      institution: "Beijing Normal University",
      period: "2015–2019",
    },
    {
      id: "bnu-lecturer",
      title: "Lecturer",
      department: "School of Information Science and Technology",
      institution: "Beijing Normal University",
      period: "2010–2015",
    },
  ],
  technicalSkills: [
    {
      id: "stem-instruction",
      category: "STEM instruction and lab design",
      details:
        "AP/IB mathematics, computer science and physics tutoring, secondary school AI lectures and hands-on Python workshops.",
    },
    {
      id: "edu-llm",
      category: "Educational LLM development",
      details:
        "MuduoLLM research and development, curriculum-aligned tutoring and AI-assisted assessment.",
    },
    {
      id: "coding-agents",
      category: "AI coding agents",
      details:
        "OpenAI Codex and Anthropic's Claude Code for writing, running and debugging Python, reviewing generated code and checking results against source data.",
    },
    {
      id: "programming",
      category: "Programming and scientific computing",
      details: "Python, C++, MATLAB and C.",
    },
    {
      id: "ml",
      category: "Machine learning",
      details:
        "Transformer architectures and self-attention, convolutional neural networks (CNNs), computer vision and natural language processing.",
    },
    {
      id: "data-analysis",
      category: "Data analysis and statistical modelling",
      details:
        "Educational data analysis, predictive modelling, multimodal data processing, and time-series analysis of heart rate and accelerometer readings.",
    },
    {
      id: "edu-systems",
      category: "Educational system design",
      details:
        "Learning analytics platforms, AI-enabled assessment, intelligent system prototyping and AI application deployment.",
    },
    {
      id: "signal-hardware",
      category: "Signal processing and hardware",
      details:
        "Digital signal processing, wireless communications, Raspberry Pi, IoT systems and wearable device development.",
    },
  ],
  referencesNote: "Available upon request.",
};
