import { k12StemOutreach } from "./teaching";

const [cnnPlan, transformerPlan, runningMonitorPlan] = k12StemOutreach.workshops;

export const sampleWorkshops = [
  {
    id: cnnPlan.id,
    title: "How Machines See — Understanding CNNs",
    objectives: "Explain pixels, convolution, and feature extraction, then connect features to CNN-based image classification.",
    activity: "Apply simple filters to an image and compare how they reveal edges and other visual features.",
    extension: cnnPlan.description,
  },
  {
    id: transformerPlan.id,
    title: "How Language Models Work — From Attention to Transformers",
    objectives: "Explain tokens, embeddings, contextual representations, attention, and how Transformers support language generation.",
    activity: "Use token cards to relate a word to relevant context and compare how changing the context changes the prediction.",
    extension: transformerPlan.description,
  },
  {
    id: runningMonitorPlan.id,
    title: "Build with AI — Python & AI Coding Agents",
    objectives: "Break an idea into requirements, implement a small Python solution with a coding assistant, and test and debug the output with human oversight.",
    activity: "Design, build, test, and refine a small application. Check generated code and document the test cases.",
    extension: runningMonitorPlan.description,
  },
];

export const careerKickstartCourses = [
  {
    title: "AP Cybersecurity",
    status: "Launched in the 2026–27 school year. The first regular exam is scheduled for May 2027.",
    url: "https://apcentral.collegeboard.org/courses/ap-cybersecurity/adopt",
  },
  {
    title: "AP Networking",
    status: "Third and final pilot in 2026–27. Broader launch is planned for 2027–28.",
    url: "https://apcentral.collegeboard.org/courses/ap-networking/adopt",
  },
];

export const collaborationAreas = [
  { title: "AI Education & Curriculum Innovation", description: "AI literacy curricula, AI education programs, and interactive learning resources." },
  { title: "STEM Instruction & Academic Enrichment", description: "Mathematics, physics, computing, AP and IB curriculum support, and interdisciplinary learning." },
  { title: "Guest Lectures & Workshops", description: "AI foundations, computer vision and CNNs, Transformers and language models, and AI-assisted programming." },
  { title: "Educational Program Development", description: "Academic program planning, curriculum development, educational innovation, and quality assurance." },
  { title: "Interactive Educational Technology", description: "Interactive applications and AI-assisted tools for teaching, learning, and assessment." },
];
