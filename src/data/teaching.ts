import { annualTeachingPeriodsThreshold } from "./profile";

export type TeachingLevel = "undergraduate" | "graduate";

export interface CourseEntry {
  id: string;
  title: string;
  years: string;
  level: TeachingLevel;
  scope: string;
}

export type AwardLevel =
  | "Provincial- and Ministerial-Level Award"
  | "University-Level Award";

export interface TeachingAward {
  id: string;
  title: string;
  issuer?: string;
  years: string;
  level: AwardLevel;
  highlighted?: boolean;
}

export interface TeachingReformProject {
  id: string;
  project: string;
  levelSource: string;
  funding: string;
  period: string;
  role: string;
}

export interface ApIbSubjectRow {
  subject: string;
  advancedPlacement: string[];
  ibDiploma: string[];
}

export interface StemWorkshop {
  id: string;
  title: string;
  description: string;
}

export interface MathContestPrep {
  name: string;
  description: string;
}

export const teachingSummary =
  `Taught undergraduate and graduate courses at Beijing Normal University, from probability and information theory to AI, signal and image processing, communications, the Internet of Things, and Python programming. The annual university teaching workload averaged more than ${annualTeachingPeriodsThreshold} teaching periods. Student evaluations consistently rated teaching effectiveness and course quality highly.`;

export const undergraduateCourses: CourseEntry[] = [
  {
    id: "ug-probability",
    title: "Probability Theory and Stochastic Processes",
    years: "2020–2025",
    level: "undergraduate",
    scope:
      "Required for Computer Science and Artificial Intelligence students. Covers probability models and stochastic processes.",
  },
  {
    id: "ug-intro-ai",
    title: "Introduction to Artificial Intelligence",
    years: "2017–2023",
    level: "undergraduate",
    scope:
      "Required course on AI and intelligent systems. Covers search, knowledge representation, reasoning, machine learning, neural networks, deep learning fundamentals, computer vision, and natural language processing. Examines practical applications and their ethical and social implications.",
  },
  {
    id: "ug-modern-comm",
    title: "Modern Communication Principles",
    years: "2012–2022",
    level: "undergraduate",
    scope:
      "Required course on communication systems, signal transmission, modulation and demodulation, and modern communication technologies.",
  },
  {
    id: "ug-python-internship",
    title: "Professional Internship II – Python Programming",
    years: "2019–2020",
    level: "undergraduate",
    scope:
      "Covers Python fundamentals, computational thinking, data structures, algorithms, and object-oriented programming. Applies Python to data analysis, visualization, and AI programming.",
  },
  {
    id: "ug-iot-internship",
    title: "Professional Internship I – Internet of Things and its Applications",
    years: "2018–2019",
    level: "undergraduate",
    scope:
      "Required hands-on course on Internet of Things systems, sensing, data acquisition, applied system design, and engineering practice.",
  },
  {
    id: "ug-info-security",
    title: "Information Security Foundations and Practice",
    years: "2017–2018",
    level: "undergraduate",
    scope:
      "Elective on information security concepts and their practical applications.",
  },
  {
    id: "ug-mobile-comm",
    title: "Mobile Communications",
    years: "2016–2017",
    level: "undergraduate",
    scope:
      "Elective on mobile networks, wireless transmission, and cellular communication technologies.",
  },
  {
    id: "ug-dsp-dip",
    title: "Digital Signal Processing and Digital Image Processing",
    years: "2010–2016",
    level: "undergraduate",
    scope:
      "Required course on discrete-time signals and systems, Fourier analysis, digital filters, image processing, and digital signal processing applications.",
  },
  {
    id: "ug-design-thinking",
    title: "Design Thinking",
    years: "2015–2016",
    level: "undergraduate",
    scope:
      "Elective on creative thinking, interdisciplinary design, and student-centred problem solving.",
  },
];

export const graduateCourses: CourseEntry[] = [
  {
    id: "grad-stochastic",
    title: "Stochastic Processes",
    years: "2020–2025",
    level: "graduate",
    scope:
      "Foundational graduate course on stochastic modelling, Markov processes, and random signals, with applications in business analysis, communications, and data systems.",
  },
  {
    id: "grad-digital-comm",
    title: "Digital Communication Theory",
    years: "2016–2022",
    level: "graduate",
    scope:
      "Foundational graduate course on digital modulation, coding, transmission theory, and the analysis of communication systems.",
  },
  {
    id: "grad-info-theory",
    title: "Information Theory Foundations",
    years: "2017–2020",
    level: "graduate",
    scope:
      "Foundational graduate course on entropy, channel capacity, source coding, and information transmission.",
  },
];

export const universityCourseCount = undergraduateCourses.length + graduateCourses.length;

export const teachingAwards: TeachingAward[] = [
  {
    id: "award-baogang-2022",
    title: "Baogang Outstanding Teacher Award",
    issuer: "Baogang Education Foundation",
    years: "2022",
    level: "Provincial- and Ministerial-Level Award",
    highlighted: true,
  },
  {
    id: "award-beijing-first-2022",
    title:
      "Beijing Higher Education Teaching Achievement Award, First Prize (Ranked First)",
    years: "2022",
    level: "Provincial- and Ministerial-Level Award",
    highlighted: true,
  },
  {
    id: "award-beijing-thesis-2022",
    title: "Beijing Outstanding Undergraduate Thesis Supervisor",
    issuer: "Beijing Municipal Education Commission",
    years: "2022",
    level: "Provincial- and Ministerial-Level Award",
    highlighted: true,
  },
  {
    id: "award-national-innovation-2022",
    title:
      "Advisor, National College Student Innovation and Entrepreneurship Annual Conference Selected Project",
    years: "2022",
    level: "University-Level Award",
  },
  {
    id: "award-bnu-teaching-first-2021",
    title:
      "Beijing Normal University Teaching Achievement Award, First Prize (Ranked First)",
    years: "2021",
    level: "University-Level Award",
  },
  {
    id: "award-bnu-basic-edu-2021",
    title:
      "Beijing Normal University Basic Education Teaching Achievement Award, Second Prize (Ranked First)",
    years: "2021",
    level: "University-Level Award",
  },
  {
    id: "award-liyun-2021",
    title: "Beijing Normal University Li Yun Outstanding Young Teacher Award",
    years: "2021",
    level: "University-Level Award",
  },
  {
    id: "award-internship-2021",
    title:
      "Beijing Normal University Outstanding Undergraduate Internship Supervisor",
    years: "2021",
    level: "University-Level Award",
  },
  {
    id: "award-jingshi-cup-2021",
    title:
      "Advisor, First Prize Project, 29th Jingshi Cup Extracurricular Academic and Scientific Works Competition",
    years: "2021",
    level: "University-Level Award",
  },
  {
    id: "award-top-ten-2020",
    title:
      "Beijing Normal University Top Ten Most Popular Undergraduate Teachers",
    years: "2020",
    level: "University-Level Award",
  },
  {
    id: "award-national-student-prog-2016-2020",
    title:
      "National College Student Innovation and Entrepreneurship Training Program Outstanding Project Advisor",
    years: "2016–2020",
    level: "University-Level Award",
  },
  {
    id: "award-freshman-advisor",
    title: "Beijing Normal University Outstanding Freshman Advisor",
    years: "2016, 2021, 2022",
    level: "University-Level Award",
  },
  {
    id: "award-high-quality-course-2015",
    title: "Beijing Normal University High-Quality Course Award, First Prize",
    years: "2015",
    level: "University-Level Award",
  },
  {
    id: "award-tongding-2014",
    title: "Tongding Young Faculty Excellence Award",
    years: "2014",
    level: "University-Level Award",
  },
  {
    id: "award-bnu-undergrad-2014",
    title: "Beijing Normal University Outstanding Undergraduate Teaching Award",
    years: "2014",
    level: "University-Level Award",
  },
  {
    id: "award-beijing-skills-2011",
    title:
      "Beijing Young University Teachers' Teaching Skills Competition, Second Prize",
    years: "2011",
    level: "Provincial- and Ministerial-Level Award",
    highlighted: true,
  },
];

export const teachingAwardRoles: Readonly<Record<string, string>> = {
  "award-baogang-2022": "Individual teaching award",
  "award-beijing-first-2022": "Teaching achievement · ranked first",
  "award-beijing-thesis-2022": "Thesis supervision",
  "award-national-innovation-2022": "Student project · advisor",
  "award-bnu-teaching-first-2021": "Teaching achievement · ranked first",
  "award-bnu-basic-edu-2021": "Teaching achievement · ranked first",
  "award-liyun-2021": "Individual teaching award",
  "award-internship-2021": "Internship supervision",
  "award-jingshi-cup-2021": "Student project · advisor",
  "award-top-ten-2020": "Individual teaching recognition",
  "award-national-student-prog-2016-2020": "Project advisor recognition",
  "award-freshman-advisor": "Academic advising",
  "award-high-quality-course-2015": "Course award",
  "award-tongding-2014": "Individual faculty award",
  "award-bnu-undergrad-2014": "Individual teaching award",
  "award-beijing-skills-2011": "Teaching competition award",
};

export const teachingReformProjects: TeachingReformProject[] = [
  {
    id: "reform-robotics",
    project:
      "Artificial Intelligence Innovation Practice Course Development Based on Robotics Platform",
    levelSource: "University-level curriculum and instructional innovation project",
    funding: "RMB 50,000",
    period: "2021–2022",
    role: "Principal Investigator",
  },
  {
    id: "reform-cs-program",
    project: "Comprehensive Reform of Computer Science Program",
    levelSource: "National-level curriculum and instructional innovation project",
    funding: "RMB 80,000",
    period: "2019–2020",
    role: "Principal Investigator",
  },
  {
    id: "reform-kg-frontier",
    project:
      'Knowledge-Graph-Based Teaching Reform for "Frontier Technologies in Electronic Information"',
    levelSource: "University-level curriculum and instructional innovation project",
    funding: "RMB 20,000",
    period: "2018–2019",
    role: "Principal Investigator",
  },
];

export const graduateSupervision = {
  total: 18,
  thesisHonours: 12,
  summary:
    "Supervised 18 documented full-time master's students in academic and professional programs. Their research covered information and communication engineering, computer science, AI, wearable sensing, educational technology, computer vision, and learning analytics.",
};

export const undergraduateSupervisionSummary =
  "Supervised undergraduate theses and capstone projects, primarily in AI, wearable sensing, educational technology, computer vision, and AI-based learning analytics.";

export const undergraduateThesisOutcomes = [
  { topic: "Multiplexing methods for 5G cellular communications", distinction: "University-level excellent thesis" },
  { topic: "Semantic retrieval robotics", distinction: "College-level excellent thesis" },
  { topic: "Acquisition and analysis of cardiac and pulse signals", distinction: "College-level excellent thesis" },
  { topic: "Physiological sensing for emotion recognition", distinction: "College-level excellent thesis" },
  { topic: "Blockchain-based food traceability", distinction: "College-level excellent thesis" },
  { topic: "Edge hardware for face recognition", distinction: "College-level excellent thesis" },
  { topic: "Privacy protection for wearable sensor data", distinction: "College-level excellent thesis" },
  { topic: "Physiological sensing for learning immersion assessment", distinction: "College-level excellent thesis" },
  { topic: "Classroom teaching evaluation with statistical and machine-learning models", distinction: "University-level excellent thesis" },
  { topic: "Intelligent vehicle traffic simulation", distinction: "Beijing Outstanding Undergraduate Thesis" },
  { topic: "Explainable design for lightweight scene-text detection", distinction: "University-level excellent thesis" },
];

export const classAdvisingNotes: string[] = [
  "Served as class advisor to 52 full-time academic master's students in Computer Science (2018–2021).",
  "Served as a first-year student advisor (2011–2025), helping undergraduates adjust to university, choose a major, plan their studies, and explore careers.",
];

export const k12StemOutreach = {
  apIbIntro:
    "These proposed curriculum focus areas use the College Board Advanced Placement (AP) and International Baccalaureate (IB) Diploma Programme course names shown below. SL and HL indicate standard and higher level.",
  apIbSubjects: [
    {
      subject: "Mathematics",
      advancedPlacement: [
        "AP Precalculus",
        "AP Calculus AB",
        "AP Calculus BC",
        "AP Statistics",
      ],
      ibDiploma: [
        "Mathematics: analysis and approaches (SL, HL)",
        "Mathematics: applications and interpretation (SL, HL)",
      ],
    },
    {
      subject: "Computer Science",
      advancedPlacement: [
        "AP Computer Science Principles",
        "AP Computer Science A",
      ],
      ibDiploma: ["Computer science (SL, HL)"],
    },
    {
      subject: "Physics",
      advancedPlacement: [
        "AP Physics 1: Algebra-Based",
        "AP Physics 2: Algebra-Based",
        "AP Physics C: Mechanics",
        "AP Physics C: Electricity and Magnetism",
      ],
      ibDiploma: ["Physics (SL, HL)"],
    },
  ] as ApIbSubjectRow[],
  relatedIbNote:
    "Related topics include AI and computing in Digital society, engineering projects in Design technology, and applied physics in Astronomy where schools offer the IB-approved syllabus.",
  mathContests: [
    {
      name: "AMC 8",
      description:
        "Use diagrams and systematic counting to solve problems involving ratios, geometry, and probability.",
    },
    {
      name: "AMC 10",
      description:
        "Work through timed sets in algebra, geometry, and number theory, then compare solution strategies.",
    },
  ] as MathContestPrep[],
  secondaryLecturesIntro:
    "Delivered AI outreach lectures and provided on-site STEM guidance to secondary students at schools including Beijing Tongzhou No. 6 Middle School and Zhengzhou Foreign Language Middle School. The sample workshop plans below pair each topic with a hands-on exercise.",
  workshops: [
    {
      id: "workshop-cnn",
      title: "A Brief History of AI and a Hands-on Introduction to Classic CNNs",
      description:
        "Students trace the shift from rule-based systems and the perceptron to convolutional neural networks (CNNs) and transformers. Using OpenAI Codex, they train a small LeNet-style CNN on clothing images, inspect its first-layer feature maps, and test it on images set aside from training.",
    },
    {
      id: "workshop-transformers",
      title: "Transformers in Large Language Models — Principles and Practice",
      description:
        'Students break a sentence into tokens and use query, key, and value cards to model one self-attention calculation. They then change "river bank" to "savings bank" in a prompt and compare a small language model\'s next-token probabilities.',
    },
    {
      id: "workshop-running-monitor",
      title: "Build a Running Monitor with Codex and Python",
      description:
        "Students use OpenAI Codex to write and run a Python monitor for a sample running session. They align heart rate and three-axis acceleration by timestamp, plot the two signals, and check the detected running and recovery intervals against the session log.",
    },
  ] as StemWorkshop[],
};
