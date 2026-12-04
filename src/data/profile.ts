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

export interface TechnicalSkillGroup {
  id: string;
  category: string;
  details: string;
}

export interface AcademicProfile {
  fullName: string;
  displayName: string;
  portfolioTitle: string;
  subtitle: string;
  formerRole: string;
  specialties: string[];
  location: string;
  email: string;
  avatarPath: string;
  cvPath: string;
  introduction: string;
  researchInterests: string[];
  education: EducationEntry[];
  appointments: AcademicAppointment[];
  technicalSkills: TechnicalSkillGroup[];
  referencesNote: string;
}

export const bnuCollegeName = "College of Information Science and Technology";
export const annualTeachingPeriodsThreshold = 200;

export const bnuTeachingAndResearch = {
  years: 15,
  period: "2010–2025",
  institution: "Beijing Normal University",
};
const formerBnuRole =
  "Former Professor and Vice Dean, Faculty of Artificial Intelligence, Beijing Normal University";

export const profile: AcademicProfile = {
  fullName: "Junqi Guo",
  displayName: "Junqi Guo, Ph.D.",
  portfolioTitle: "Academic & Professional Portfolio",
  subtitle: "AI Researcher · Academic Leader · STEM Educator",
  formerRole: formerBnuRole,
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
  introduction:
    `I bring ${bnuTeachingAndResearch.years} years of university teaching and research at ${bnuTeachingAndResearch.institution} to my work in educational AI.`,
  researchInterests: [
    "Educational large language models (LLMs) for guided tutoring and curriculum-aligned assessment",
    "AI literacy and coding agents in secondary STEM education, including AP and IB mathematics, computer science, and physics",
    "Computer vision, AI in education (AIED), and multimodal learning analytics for teaching assessment",
    "Wearable sensing and physiological signal analysis for activity recognition and health monitoring",
    "Advanced signal processing and next-generation communication technologies",
    "Internet of Things (IoT) applications in education",
  ],
  education: [
    {
      id: "phd-pku",
      degree: "Ph.D. in Information and Communication Engineering",
      institution: "Peking University",
      location: "China",
      institutionNote: "2026 QS World University Rankings: 14th",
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
      department: bnuCollegeName,
      institution: "Beijing Normal University",
      period: "2015–2019",
    },
    {
      id: "bnu-lecturer",
      title: "Lecturer",
      department: bnuCollegeName,
      institution: "Beijing Normal University",
      period: "2010–2015",
    },
  ],
  technicalSkills: [
    {
      id: "stem-instruction",
      category: "STEM instruction and lab design",
      details:
        "Tutoring in AP and IB mathematics, computer science, and physics. Secondary school AI lectures and hands-on Python workshop design.",
    },
    {
      id: "edu-llm",
      category: "Educational LLM development",
      details:
        "MuduoLLM research and development, curriculum-aligned tutoring, and AI-assisted assessment.",
    },
    {
      id: "coding-agents",
      category: "AI coding agents",
      details:
        "OpenAI Codex and Anthropic's Claude Code for writing, running, and debugging Python code, reviewing generated code, and checking results against source data.",
    },
    {
      id: "programming",
      category: "Programming and scientific computing",
      details: "Python, C++, MATLAB, and C.",
    },
    {
      id: "ml",
      category: "Machine learning",
      details:
        "Transformer architectures and self-attention, convolutional neural networks (CNNs), computer vision, and natural language processing.",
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
        "Learning analytics platforms, AI-enabled assessment, intelligent system prototyping, and AI application deployment.",
    },
    {
      id: "signal-hardware",
      category: "Signal processing and hardware",
      details:
        "Digital signal processing, wireless communications, Raspberry Pi, IoT systems, and wearable device development.",
    },
  ],
  referencesNote: "References available upon request.",
};

export function getProfileSummary(principalInvestigatorProjectCount: number) {
  return [
    {
      title: "Academic & Professional Background",
      paragraphs: [
        `I spent ${bnuTeachingAndResearch.years} years teaching and conducting research at ${bnuTeachingAndResearch.institution} (${bnuTeachingAndResearch.period}). I began in the ${bnuCollegeName} and later joined the Faculty of Artificial Intelligence (2019–2025). I advanced from Lecturer to Associate Professor and then Professor, and also served as Vice Dean.`,
        "The university is known for teacher education and educational innovation, including research in AI-enabled education and smart learning. It was ranked joint 247th in the 2026 QS World University Rankings.",
      ],
    },
    {
      title: "Research Expertise",
      paragraphs: [
        "My research focuses on AI in education, including teaching and learning assessment and the analysis of multimodal educational data. I also study wearable sensing and physiological signals for learning analytics, physical fitness assessment, and health monitoring.",
        `I published research in AI and signal and information processing in international journals and conference proceedings. I served as principal investigator on ${principalInvestigatorProjectCount} funded research projects and as a key team member on other projects. This work spanned national, municipal, university, and industry funding, including grants from the National Natural Science Foundation of China (NSFC) and joint projects with industry partners.`,
      ],
    },
    {
      title: "Academic Leadership",
      paragraphs: [
        "I served as Vice Dean and previously headed the Department of Electronics. As Vice Dean, I led undergraduate program and curriculum development across the Beijing and Zhuhai campuses and supported academic quality assurance, including the periodic undergraduate teaching evaluation.",
      ],
    },
    {
      title: "Teaching & Educational Experience",
      paragraphs: [
        `At Beijing Normal University, my annual teaching workload averaged more than ${annualTeachingPeriodsThreshold} university teaching periods. I taught undergraduate and graduate courses, developed curricula, and advised students. My record includes graduate supervision, undergraduate thesis and capstone supervision, and awards for teaching and mentorship.`,
      ],
    },
    {
      title: "Technology Development",
      paragraphs: [
        "I am interested in applying AI research and teaching experience to educational software and interactive learning tools. AI Explorer, an interactive AI education platform, is in development.",
      ],
    },
  ];
}
