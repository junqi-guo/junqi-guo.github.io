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
  highlights: string[];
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
      "Contributed to the research and development of MuduoLLM with the Faculty of Artificial Intelligence at Beijing Normal University. The university and TAL Education Group developed the model around China's school curriculum. It supports guided tutoring, generates practice questions for specific learning objectives and helps teachers prepare lessons. Beijing schools gained trial access in 2025.",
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
      "Developed a scenario-driven sensing and computing framework for wearable devices, with applications in intelligent physical fitness testing, mobile health monitoring, and rehabilitation movement recognition. Contributions include physiological signal modeling using PPG data, deep learning models combining 1D-CNN and LSTM for adolescent physical fitness classification, wearable cardiopulmonary fitness assessment using XGBoost and Bayesian hyperparameter optimization, and self-learning motion recognition for post-operative rehabilitation monitoring.",
    keywords: [
      "Wearable Sensing",
      "PPG Signal Modeling",
      "1D-CNN & LSTM",
      "XGBoost",
      "Mobile Health",
    ],
  },
  {
    id: "contrib-edu-info-processing",
    title:
      "Intelligent Information Processing for Educational Management and Evaluation",
    summary:
      "Developed AI-enabled models and systems for educational resource management, learning analytics, online education data protection, and classroom evaluation. Contributions include physiological-data-driven learner cognitive load detection, blockchain-enabled digital rights management for online education multimedia resources, and image-composition-based assessment of children's analogical reasoning.",
    keywords: [
      "Learning Analytics",
      "Cognitive Load Detection",
      "Classroom Evaluation",
      "Educational DRM",
    ],
  },
  {
    id: "contrib-image-processing",
    title:
      "Image Processing, Image Retrieval, and Intelligent Medical/Educational Applications",
    summary:
      "Conducted research on image retrieval, object recognition, image preprocessing, and small-sample image recognition. Contributions include field-of-experts-based noisy image retrieval, weighted-learning-instance retrieval models, optimized CNN-based image recognition, and medical image recognition with economic value.",
    keywords: [
      "Image Retrieval",
      "Computer Vision",
      "CNN Optimization",
      "Medical Imaging",
    ],
  },
];

export const appliedImpactCases: AppliedImpactCase[] = [
  {
    id: "impact-ai-classroom",
    title: "AI-Enabled Teaching and Learning Assessment",
    badge: "Ministry of Education National Exemplary Scenario (1 of 18, 2023)",
    highlights: [
      "Served as Principal Investigator and led the project of the Innovative AI-Enabled Classroom Teaching Assessment System, selected by the Ministry of Education of China as one of only 18 national exemplary application scenarios for AI + Higher Education in 2023.",
      "The project developed an advanced smart education platform designed to transform traditional classroom evaluation through artificial intelligence and data-driven educational analytics. It designed an integrated AI assessment framework combining computer vision, natural language processing, multimodal learning analytics, ensemble learning, and statistical modeling to enable intelligent, real-time analysis of teaching effectiveness, student engagement, classroom interaction, and instructional quality.",
      "The system established a scalable and interpretable AI-driven teaching evaluation model capable of quantitatively analyzing complex classroom teaching and learning behaviors across multiple dimensions. It quantified and visualized 15 categories of indicators across teacher, student, and slide deck content dimensions, including teacher behavior, teaching posture, teaching tool use, courseware dependence, emotion, movement, gaze, student behavior, attention, activity level, syllabus knowledge-point deviation, key knowledge points, and sensitive words.",
      "The system was deployed in Smart Classroom 102 of the Faculty of Artificial Intelligence at Beijing Normal University and used to support AI-assisted teaching evaluation for award-winning faculty members and the 2024 Faculty of Artificial Intelligence teaching skills selection process.",
      "The research outcomes contributed to the advancement of AI-enabled smart education technologies and supported the digital transformation of higher education teaching management, instructional quality assurance, and educational decision-making. AI data models developed through this project have been integrated into smart education products of Hangzhou Hikvision Digital Technology Co., Ltd. and deployed in hundreds of primary and secondary schools across multiple provinces in China.",
    ],
  },
  {
    id: "impact-wearable-health",
    title:
      "Wearable Intelligent Sensing and Physiological Signal Analysis, AI-Based Smart Health Monitoring",
    badge: "BNU-SMARTBAND-V1.0 & -V2.0 Field Deployment",
    highlights: [
      "Served as Principal Investigator and led projects including Wearable Real-Time Monitoring System for Teenagers' Physical Fitness and Health, AI-Based Physical Fitness Evaluation Model for Teenagers Using Intelligent Wearable Devices, and PPG Physiological Signal Feature Extraction Scheme for Sports Evaluation. These projects collectively focused on wearable intelligent sensing and computing technologies for physical fitness evaluation and health monitoring in secondary school physical education settings.",
      "Representative research outcomes included the independently developed wearable physical fitness monitoring systems BNU-SMARTBAND-V1.0 and -V2.0, both of which were successfully deployed in physical education teaching and testing practices at Beijing Tongzhou District No. 6 Middle School.",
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
