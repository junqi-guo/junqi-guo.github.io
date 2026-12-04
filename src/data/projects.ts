export interface ApprovedProjectEvidence {
  approvedForPublication: true;
  features?: string[];
  metrics?: { value: string; label: string }[];
  architectureSteps?: { title: string; description: string }[];
  architecture?: string[];
  methodology?: string[];
  personalContributions?: string[];
  contributors?: string[];
  screenshots?: { src: `/${string}`; width: number; height: number; alt: string; caption: string }[];
  demoUrl?: `https://${string}`;
  repositoryUrl?: `https://${string}`;
  references?: { label: string; url: `https://${string}` }[];
}

export interface EducationProject {
  id: string;
  name: string;
  type: string;
  description: string;
  status?: string;
  creatorCredit?: string;
  verifiedPublicVersion?: string;
  learningGoals?: string[];
  evidence?: ApprovedProjectEvidence;
}

export const aiExplorer = {
  id: "ai-explorer",
  name: "AI Explorer",
  type: "Interactive AI Education Platform",
  status: "In Development",
  description:
    "An interactive AI education platform designed to make AI concepts and algorithms accessible through visual explanations and hands-on exploration.",
  learningGoals: [
    "Build conceptual understanding by connecting AI algorithms with their mathematical and computational foundations.",
    "Use visual explanations to connect AI theory with practical applications.",
    "Design hands-on activities where learners can test ideas and explain what they observe.",
  ],
} satisfies EducationProject & { learningGoals: string[] };

export const escapeFromMars = {
  id: "escape-from-mars",
  name: "Escape from Mars",
  type: "Interactive Mathematics Adventure Game",
  status: "Released · V2.0",
  description:
    "An English and Mandarin mathematics game for Grades 7–9. Learners solve problems to repair mission systems on Mars and can practise by grade, topic and difficulty.",
  creatorCredit: "Published edition credited to junqi",
  evidence: {
    approvedForPublication: true,
    demoUrl: "https://junqi-guo.github.io/escape-from-mars/",
    metrics: [
      { value: "466", label: "practice questions" },
      { value: "395", label: "knowledge points with questions" },
      { value: "7", label: "mathematics domains" },
      { value: "10", label: "adventure chapters" },
      { value: "8", label: "answer types" },
      { value: "80", label: "English and Mandarin narration clips" },
    ],
    features: [
      "Adventure Mode uses three difficulty profiles and four questions per chapter. NOVA guides the story with prerecorded dialogue.",
      "Practice Mode supports self-directed work by grade and curriculum topic, using formats such as fractions, number-line placement and coordinate-plane interactions.",
      "Wrong Answer Review lets learners retry missed questions. The Learning Dashboard shows activity and accuracy using progress saved in the current browser.",
    ],
    architectureSteps: [
      { title: "Interactive frontend", description: "HTML, CSS and JavaScript with Vite, bilingual navigation and SVG mathematics interactions." },
      { title: "Serverless API", description: "Cloudflare Workers delivers questions selected by curriculum topic and difficulty." },
      { title: "Mathematics evaluation", description: "The backend checks answers and evaluates supported equivalent expressions." },
    ],
    methodology: [
      "The release workflow uses GitHub Actions to build and publish the Vite frontend to GitHub Pages. The source includes automated checks for adventure state, question delivery and grading.",
    ],
    screenshots: [
      { src: "/projects/mars-home.webp", width: 1100, height: 825, alt: "Version 2.0 main menu with adventure, practice, review and dashboard options.", caption: "Main menu and four learning modes." },
      { src: "/projects/mars-adventure.webp", width: 1100, height: 825, alt: "Adventure setup with grade choices and three missions that use different difficulty mixes.", caption: "Grade and difficulty selection in Adventure Mode." },
      { src: "/projects/mars-practice.webp", width: 1100, height: 825, alt: "Practice filters for grade, category, topic and difficulty above a question search field.", caption: "Curriculum-based practice with 466 questions." },
    ],
  },
} satisfies EducationProject;

export const educationSoftwareProjects: EducationProject[] = [aiExplorer, escapeFromMars];
