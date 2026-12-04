export type GrantRole = "Principal Investigator" | "Core Participant";

export interface ResearchContribution {
  id: string;
  title: string;
  summary: string;
  keywords: string[];
}

export interface AppliedImpactCase {
  id: string;
  title: string;
  badge: string;
  officialTitle?: string;
  highlights: string[];
  announcementUrl?: string;
}

export interface FundedGrant {
  id: string;
  project: string;
  source: string;
  funding: string;
  period: string;
  startYear: number;
  role: GrantRole;
}

export const researchContributions: ResearchContribution[] = [
  {
    id: "contrib-muduollm",
    title: "Educational Large Language Model Development at Beijing Normal University",
    summary:
      "Contributed to MuduoLLM research and development as part of the Faculty of Artificial Intelligence at Beijing Normal University. The university and TAL Education Group developed the model to align with China's school curriculum. It supports guided tutoring, generates practice questions for specific learning objectives, and helps teachers prepare lessons. Beijing schools gained trial access in 2025.",
    keywords: [
      "MuduoLLM",
      "Curriculum-Aligned LLMs",
      "Guided Tutoring",
      "TAL Education Group",
    ],
  },
  {
    id: "contrib-wearable-sensing",
    title: "Scenario-Driven Wearable Sensing and Computing",
    summary:
      "Developed a framework for using wearable devices in physical fitness testing, mobile health monitoring, and movement recognition during rehabilitation. The work included modelling photoplethysmography (PPG) signals and combining one-dimensional convolutional neural networks (1D CNNs) with long short-term memory (LSTM) networks to classify adolescent physical fitness. It also used XGBoost with Bayesian hyperparameter optimization to assess cardiopulmonary fitness using wearable sensors and applied self-learning motion recognition to monitor postoperative rehabilitation.",
    keywords: [
      "Wearable Sensing",
      "PPG Signal Modelling",
      "1D CNNs and LSTM",
      "XGBoost",
      "Mobile Health",
    ],
  },
  {
    id: "contrib-edu-info-processing",
    title:
      "Intelligent Information Processing for Educational Management and Evaluation",
    summary:
      "Developed AI-enabled models and systems for managing educational resources, analyzing learning data, protecting online education data, and assessing classroom teaching. The work used physiological data to detect learners' cognitive load, blockchain to manage digital rights for online multimedia learning resources, and image composition to assess children's analogical reasoning.",
    keywords: [
      "Learning Analytics",
      "Cognitive Load Detection",
      "Classroom Evaluation",
      "Digital Rights Management",
    ],
  },
  {
    id: "contrib-image-processing",
    title:
      "Image Processing and Retrieval for Medical and Educational Applications",
    summary:
      "Studied image retrieval, object recognition, image preprocessing, and recognition with small training samples. The work used field-of-experts models to retrieve noisy images, weighted training instances for retrieval, and optimized convolutional neural networks for image recognition. It also explored medical image recognition for applications with economic value.",
    keywords: [
      "Image Retrieval",
      "Computer Vision",
      "CNN Optimization",
      "Medical Imaging",
    ],
  },
];

export const educationalAiResearchInterests = [
  "Educational Large Language Models",
  "Intelligent Tutoring Systems",
  "Multimodal Learning Analytics",
  "AI-Assisted Teaching and Assessment",
  "Personalized Learning Technologies",
];

export const classroomAssessmentRecognition = {
  id: "impact-ai-classroom",
  inauguralCaseCount: 18,
  year: 2024,
  selectingBody: "China's Ministry of Education",
};

export const appliedImpactCases: AppliedImpactCase[] = [
  {
    id: classroomAssessmentRecognition.id,
    title: 'Innovation “AI+” Classroom Teaching Intelligent Evaluation',
    officialTitle: '创新“AI+”课堂教学智能评测',
    badge: `Ministry of Education Exemplary Application Case (1 of ${classroomAssessmentRecognition.inauguralCaseCount}, ${classroomAssessmentRecognition.year})`,
    announcementUrl:
      "https://news.bnu.edu.cn/zx/zhxw/d14eb5fbbf54470fae517b2d2996825c.htm",
    highlights: [
      `Led the research team behind the AI-enabled classroom teaching assessment project, which ${classroomAssessmentRecognition.selectingBody} selected in ${classroomAssessmentRecognition.year} as one of ${classroomAssessmentRecognition.inauguralCaseCount} inaugural exemplary application cases for AI in higher education.`,
      "The team built a classroom assessment platform that combines computer vision, natural language processing, multimodal learning analytics, ensemble learning, and statistical modelling. The platform was designed to analyze teaching effectiveness, student engagement, classroom interaction, and instructional quality in real time.",
      "The team designed the evaluation model to scale and produce interpretable results. It measured and visualized 15 categories of indicators for teachers, students, and slide content. Examples included teacher behaviour and posture, use of teaching tools, reliance on courseware, emotion, movement, gaze, student behaviour, attention and activity levels, departures from syllabus topics, key concepts, and sensitive words.",
      "The Faculty deployed the system in Smart Classroom 102 at Beijing Normal University. It supported AI-assisted evaluations of award-winning instructors and the Faculty of Artificial Intelligence's 2024 teaching skills selection process.",
      "The work supported the use of data in higher education teaching administration, instructional quality assurance, and decision-making. Hangzhou Hikvision Digital Technology Co., Ltd. incorporated models from the project into education products deployed in hundreds of primary and secondary schools across several provinces in China.",
    ],
  },
  {
    id: "impact-wearable-health",
    title:
      "Wearable Sensing and Physiological Signal Analysis for Health Monitoring",
    badge: "BNU-SMARTBAND-V1.0 & -V2.0 Field Deployment",
    highlights: [
      "Served as principal investigator on projects including Wearable Real-Time Monitoring System for Teenagers' Physical Fitness and Health, AI Evaluation Model for Teenagers' Physical Fitness Based on Intelligent Wearables, and PPG Physiological Signal Feature Extraction for Sports Evaluation. The projects used wearable sensing, computing, and AI for fitness assessment and health monitoring in secondary school physical education.",
      "The projects produced independently developed wearable fitness monitoring systems, BNU-SMARTBAND-V1.0 and -V2.0. Both were used in physical education classes and fitness testing at Beijing Tongzhou District No. 6 Middle School.",
    ],
  },
];

export const fundedGrants: FundedGrant[] = [
  {
    id: "grant-bnu-ai-plus",
    project: 'Innovation "AI+" Classroom Teaching Intelligent Evaluation',
    source:
      "Pilot Project for Integrated Applications of Smart Education, Beijing Normal University",
    funding: "RMB 670,000",
    period: "2022–2025",
    startYear: 2022,
    role: "Principal Investigator",
  },
  {
    id: "grant-nsfc-general",
    project:
      "Research on Learners' Immersion Experience Evaluation Model Driven by Multimodal Physiological Signals",
    source: "National Natural Science Foundation of China, General Program",
    funding: "RMB 592,000",
    period: "2020–2023",
    startYear: 2020,
    role: "Principal Investigator",
  },
  {
    id: "grant-hikvision",
    project: "AI-Based Classroom Teaching Evaluation System",
    source: "Hangzhou Hikvision Digital Technology Co., Ltd.",
    funding: "RMB 1,500,000",
    period: "2020–2021",
    startYear: 2020,
    role: "Principal Investigator",
  },
  {
    id: "grant-zhongke-ppg",
    project: "PPG Physiological Signal Feature Extraction for Sports Evaluation",
    source: "Beijing Zhongke Jiayi Technology Co., Ltd.",
    funding: "RMB 50,000",
    period: "2019–2020",
    startYear: 2019,
    role: "Principal Investigator",
  },
  {
    id: "grant-bnu-bigdata-wearable",
    project:
      "AI Evaluation Model for Teenagers' Physical Fitness Based on Intelligent Wearables",
    source:
      "Beijing Normal University Institute of Basic Education Big Data Application",
    funding: "RMB 500,000",
    period: "2018–2021",
    startYear: 2018,
    role: "Principal Investigator",
  },
  {
    id: "grant-bnu-future-edu",
    project:
      "Wearable Real-Time Monitoring System for Teenagers' Physical Fitness and Health",
    source:
      "Beijing Normal University Future Education Advanced Innovation Center",
    funding: "RMB 980,000",
    period: "2016–2018",
    startYear: 2016,
    role: "Principal Investigator",
  },
  {
    id: "grant-nsfc-young",
    project:
      "Research on Iterative Reception Techniques for Uplink Signals in Multi-User OFDM Systems",
    source:
      "National Natural Science Foundation of China, Young Scientists Fund",
    funding: "RMB 240,000",
    period: "2015–2017",
    startYear: 2015,
    role: "Principal Investigator",
  },
  {
    id: "grant-most-biofeedback",
    project:
      "Key Technologies of Machine Learning in Real-Time Biofeedback Systems",
    source: "Ministry of Science and Technology",
    funding: "RMB 90,000",
    period: "2021–2023",
    startYear: 2021,
    role: "Core Participant",
  },
  {
    id: "grant-cetc-joint",
    project:
      "Beijing Normal University - China Electronics Technology Group Artificial Intelligence Faculty Joint Project",
    source: "China Electronics Technology Group Corporation",
    funding: "RMB 18,000,000",
    period: "2020–2022",
    startYear: 2020,
    role: "Core Participant",
  },
  {
    id: "grant-ceaie-sports",
    project:
      "Research on AI-Based Athletic Talent Detection and Evaluation in Sports Competitions",
    source: "China Education Association for International Exchange",
    funding: "RMB 55,000",
    period: "2020–2022",
    startYear: 2020,
    role: "Core Participant",
  },
  {
    id: "grant-iflytek",
    project:
      "Beijing Normal University Basic Education Big Data Application Research Institute R&D Project",
    source: "iFlytek Co., Ltd.",
    funding: "RMB 10,000,000",
    period: "2018–2021",
    startYear: 2018,
    role: "Core Participant",
  },
];

export const principalInvestigatorGrants = fundedGrants.filter(
  ({ role }) => role === "Principal Investigator",
);
