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

export interface GraduateAdvisee {
  name: string;
  degree: string;
  distinction?: string;
}

export interface UndergraduateThesisAdvisee {
  name: string;
  thesisTitle: string;
  distinction: string;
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
  "Taught undergraduate and graduate courses in probability theory and stochastic processes, information theory foundations, Introduction to Artificial Intelligence, digital signal processing and digital image processing, modern communication principles, digital communications, Internet of Things and its applications, and Python programming. Annual teaching workload during the current appointment period averaged approximately 200 teaching hours, achieving consistently high student evaluation scores for teaching effectiveness and course quality.";

export const undergraduateCourses: CourseEntry[] = [
  {
    id: "ug-probability",
    title: "Probability Theory and Stochastic Processes",
    years: "2020–2025",
    level: "undergraduate",
    scope:
      "Required course for Computer Science and Artificial Intelligence students; probability models and stochastic processes.",
  },
  {
    id: "ug-intro-ai",
    title: "Introduction to Artificial Intelligence",
    years: "2017–2023",
    level: "undergraduate",
    scope:
      "Required course; fundamental principles of artificial intelligence and intelligent systems, search algorithms, knowledge representation, reasoning methods, machine learning, neural networks, deep learning fundamentals, computer vision, natural language processing, and ethical/social/practical applications of AI.",
  },
  {
    id: "ug-modern-comm",
    title: "Modern Communication Principles",
    years: "2012–2022",
    level: "undergraduate",
    scope:
      "Required course; communication systems, signal transmission, modulation and demodulation, modern communication technologies.",
  },
  {
    id: "ug-python-internship",
    title: "Professional Internship II – Python Programming",
    years: "2019–2020",
    level: "undergraduate",
    scope:
      "Python programming fundamentals and computational thinking, data structures, algorithms, object-oriented programming, data analysis, visualization, and AI-related programming applications.",
  },
  {
    id: "ug-iot-internship",
    title: "Professional Internship I – Internet of Things and its Applications",
    years: "2018–2019",
    level: "undergraduate",
    scope:
      "Required practical course; Internet of Things systems, sensing technologies, data acquisition, applied system design, and engineering practice.",
  },
  {
    id: "ug-info-security",
    title: "Information Security Foundations and Practice",
    years: "2017–2018",
    level: "undergraduate",
    scope:
      "Elective course; information security concepts and practical applications.",
  },
  {
    id: "ug-mobile-comm",
    title: "Mobile Communications",
    years: "2016–2017",
    level: "undergraduate",
    scope:
      "Elective course; mobile networks, wireless transmission, and cellular communication technologies.",
  },
  {
    id: "ug-dsp-dip",
    title: "Digital Signal Processing and Digital Image Processing",
    years: "2010–2016",
    level: "undergraduate",
    scope:
      "Required course; discrete-time signals and systems, Fourier analysis, digital filters, image processing, DSP applications.",
  },
  {
    id: "ug-design-thinking",
    title: "Design Thinking",
    years: "2015–2016",
    level: "undergraduate",
    scope:
      "Elective course; innovation-oriented thinking, interdisciplinary design, and student-centered problem solving.",
  },
];

export const graduateCourses: CourseEntry[] = [
  {
    id: "grad-stochastic",
    title: "Stochastic Processes",
    years: "2020–2025",
    level: "graduate",
    scope:
      "Graduate foundational course; stochastic modeling, Markov processes, random signals, and applications in business analysis, communication and data systems.",
  },
  {
    id: "grad-digital-comm",
    title: "Digital Communication Theory",
    years: "2016–2022",
    level: "graduate",
    scope:
      "Graduate foundational course; digital modulation, coding, transmission theory, and communication system analysis.",
  },
  {
    id: "grad-info-theory",
    title: "Information Theory Foundations",
    years: "2017–2020",
    level: "graduate",
    scope:
      "Graduate foundational course; entropy, channel capacity, source coding, and information transmission.",
  },
];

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

export const teachingReformProjects: TeachingReformProject[] = [
  {
    id: "reform-robotics",
    project:
      "Artificial Intelligence Innovation Practice Course Development Based on Robotics Platform",
    levelSource: "University-level teaching reform project",
    funding: "RMB 50,000",
    period: "2021–2022",
    role: "Principal Investigator",
  },
  {
    id: "reform-cs-program",
    project: "Comprehensive Reform of Computer Science Program",
    levelSource: "National-level teaching reform project",
    funding: "RMB 80,000",
    period: "2019–2020",
    role: "Principal Investigator",
  },
  {
    id: "reform-kg-frontier",
    project:
      'Knowledge-Graph-Based Teaching Reform for "Frontier Technologies in Electronic Information"',
    levelSource: "University-level teaching reform project",
    funding: "RMB 20,000",
    period: "2018–2019",
    role: "Principal Investigator",
  },
];

export const graduateSupervisionSummary =
  "Supervised multiple full-time academic and professional master's students in information and communication engineering, computer science, artificial intelligence, wearable sensing, educational technology, computer vision, and AI-based learning analytics. Supervised 18 master's students listed below, including multiple students whose theses were recognized as college-level excellent theses.";

export const graduateAdvisees: GraduateAdvisee[] = [
  { name: "Student 01", degree: "M.Eng.", distinction: "College-level excellent thesis" },
  { name: "Student 02", degree: "M.Eng.", distinction: "College-level excellent thesis" },
  { name: "Student 03", degree: "M.Eng.", distinction: "College-level excellent thesis" },
  { name: "Student 04", degree: "M.Eng.", distinction: "College-level excellent thesis" },
  { name: "Student 05", degree: "M.Eng." },
  { name: "Student 06", degree: "M.Eng.", distinction: "College-level excellent thesis" },
  { name: "Student 07", degree: "M.Eng.", distinction: "College-level excellent thesis" },
  { name: "Student 08", degree: "M.Eng." },
  { name: "Student 09", degree: "M.Eng.", distinction: "College-level excellent thesis" },
  { name: "Student 10", degree: "Professional Master of Engineering" },
  { name: "Student 11", degree: "M.Eng.", distinction: "College-level excellent thesis" },
  { name: "Student 12", degree: "M.Eng.", distinction: "College-level excellent thesis" },
  { name: "Student 13", degree: "M.Eng." },
  { name: "Student 14", degree: "M.Eng.", distinction: "College-level excellent thesis" },
  { name: "Student 15", degree: "M.Eng." },
  { name: "Student 16", degree: "M.Eng.", distinction: "College-level excellent thesis" },
  { name: "Student 17", degree: "M.Eng.", distinction: "College-level excellent thesis" },
  { name: "Student 18", degree: "M.Eng." },
];

export const undergraduateSupervisionSummary =
  "Supervised undergraduate theses and capstone projects mainly in artificial intelligence, wearable sensing, educational technology, computer vision, and AI-based learning analytics.";

export const undergraduateThesisAdvisees: UndergraduateThesisAdvisee[] = [
  {
    name: "Student 19",
    thesisTitle: "Undergraduate thesis",
    distinction: "University-level excellent thesis",
  },
  {
    name: "Student 20",
    thesisTitle: "Undergraduate thesis",
    distinction: "College-level excellent thesis",
  },
  {
    name: "Student 21",
    thesisTitle: "Undergraduate thesis",
    distinction: "College-level excellent thesis",
  },
  {
    name: "Student 22",
    thesisTitle: "Undergraduate thesis",
    distinction: "College-level excellent thesis",
  },
  {
    name: "Student 23",
    thesisTitle: "Undergraduate thesis",
    distinction: "College-level excellent thesis",
  },
  {
    name: "Student 24",
    thesisTitle: "Undergraduate thesis",
    distinction: "College-level excellent thesis",
  },
  {
    name: "Student 25",
    thesisTitle: "Undergraduate thesis",
    distinction: "College-level excellent thesis",
  },
  {
    name: "Student 26",
    thesisTitle: "Undergraduate thesis",
    distinction: "College-level excellent thesis",
  },
  {
    name: "Student 27",
    thesisTitle: "Undergraduate thesis",
    distinction: "University-level excellent thesis",
  },
  {
    name: "Student 28",
    thesisTitle: "Undergraduate thesis",
    distinction: "Beijing Outstanding Undergraduate Thesis",
  },
  {
    name: "Student 29",
    thesisTitle: "Undergraduate thesis",
    distinction: "University-level excellent thesis",
  },
];

export const classAdvisingNotes: string[] = [
  "Class Advisor for 52 full-time academic master's students in Computer Science, 2018–2021.",
  "Undergraduate Freshman Advisor from 2011 to 2025, supporting academic guidance, major selection, university adaptation, and career planning.",
];

export const k12StemOutreach = {
  apIbIntro:
    "Advanced Placement (AP) and International Baccalaureate Diploma Programme (IB DP). Tutoring covers both Standard Level (SL) and Higher Level (HL) for each IB subject in the table.",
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
  additionalApNote:
    "AP Cybersecurity and AP Networking (2026–27 pilot, general launch in 2027–28).",
  relatedIbNote:
    "AI and computing in Digital society, engineering projects in Design technology, and applied physics in Astronomy where schools offer the IB-approved syllabus.",
  mathContests: [
    {
      name: "AMC 8",
      description:
        "Use diagrams and systematic counting to solve problems in ratios, geometry and probability.",
    },
    {
      name: "AMC 10",
      description:
        "Work through timed sets in algebra, geometry and number theory, then compare solution strategies.",
    },
  ] as MathContestPrep[],
  secondaryLecturesIntro:
    "Delivered AI outreach lectures and provided on-site STEM guidance for secondary students. Outreach schools included Beijing Tongzhou No. 6 Middle School and Zhengzhou Foreign Language Middle School. The following workshop designs pair each topic with a hands-on exercise.",
  workshops: [
    {
      id: "workshop-cnn",
      title: "A Brief History of AI and a Hands-on Introduction to Classic CNNs",
      description:
        "Students trace the shift from rule-based systems and the perceptron to convolutional neural networks (CNNs) and transformers. With Codex, they train a small LeNet-style CNN on clothing images, inspect its first-layer feature maps and test it on images held out of training.",
    },
    {
      id: "workshop-transformers",
      title: "Transformers in Large Language Models — Principles and Practice",
      description:
        'Students break a sentence into tokens and use query, key and value cards to model one self-attention calculation. They then change "river bank" to "savings bank" in a prompt and compare a small language model\'s next-token probabilities.',
    },
    {
      id: "workshop-running-monitor",
      title: "Build a Running Monitor with Codex and Python",
      description:
        "Students use OpenAI Codex to write and run a Python monitor for a sample student running session. They align heart rate and three-axis acceleration by timestamp, plot the two signals and check the detected running and recovery intervals against the session log.",
    },
  ] as StemWorkshop[],
};
