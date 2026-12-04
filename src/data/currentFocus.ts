import {
  leadershipRoles,
  undergraduateProgramEstablishments,
  viceDeanAppointment,
} from "./leadership";
import {
  annualTeachingPeriodsThreshold,
  bnuTeachingAndResearch,
  profile,
} from "./profile";
import { publications } from "./publications";
import { educationSoftwareProjects, type EducationProject } from "./projects";
import { classroomAssessmentRecognition, educationalAiResearchInterests, principalInvestigatorGrants } from "./research";
import { teachingAwards, universityCourseCount } from "./teaching";

type Anchor = `#${string}`;

interface FocusArea {
  id: "research" | "leadership" | "education" | "software";
  title: string;
  description: string;
  topics: string[];
  foundation: string;
  evidence?: { text: string; href?: Anchor }[];
  projects?: EducationProject[];
  links?: { label: string; href: Anchor }[];
}

const professor = profile.appointments.find(({ id }) => id === "bnu-prof");
const departmentLead = leadershipRoles.find(({ id }) => id === "head-dept-electronics");
const recognition = classroomAssessmentRecognition;

export const currentFocusAreas: FocusArea[] = [
  {
    id: "research",
    title: "Educational AI Research",
    description:
      "My research interests include intelligent learning systems, educational language models, and multimodal learning analytics for teaching and assessment.",
    topics: educationalAiResearchInterests,
    foundation: "Academic Foundation",
    evidence: [
      ...(professor
        ? [{ text: `Former ${professor.title}, ${professor.department}, ${professor.institution} (${professor.period}).` }]
        : []),
      {
        text: `My research record includes ${publications.length} academic publications and ${principalInvestigatorGrants.length} funded projects as principal investigator.`,
        href: "#research-grants",
      },
      {
        text: `In ${recognition.year}, ${recognition.selectingBody} selected a project from the research team I led as one of ${recognition.inauguralCaseCount} inaugural exemplary applications of AI in higher education.`,
        href: `#${recognition.id}`,
      },
    ],
    links: [
      { label: "Explore Research", href: "#research" },
      { label: "View Publications", href: "#publications" },
    ],
  },
  {
    id: "leadership",
    title: "Academic Leadership & Curriculum Innovation",
    description:
      "I draw on academic administration experience to focus on curriculum innovation, interdisciplinary education, and quality assurance.",
    topics: [
      "Academic Program Development",
      "Curriculum Design and Development",
      "Academic Leadership and Administration",
      "Interdisciplinary Education",
      "Academic Quality Assurance",
    ],
    foundation: "Leadership Foundation",
    evidence: [
      {
        text: `Former ${viceDeanAppointment.role}, ${viceDeanAppointment.faculty}, ${viceDeanAppointment.organization} (${viceDeanAppointment.period}).`,
      },
      ...(departmentLead
        ? [{ text: `Former ${departmentLead.role} at ${departmentLead.organization}.` }]
        : []),
      {
        text: `Led ${undergraduateProgramEstablishments.count} undergraduate program establishments across two campuses and two academic fields, with curriculum development and cross-campus academic coordination.`,
        href: `#${undergraduateProgramEstablishments.detailId}`,
      },
    ],
    links: [{ label: "Explore Academic Leadership", href: "#leadership" }],
  },
  {
    id: "education",
    title: "AI & STEM Education",
    description:
      "I build on university teaching and mentorship to make mathematics, physics, computer science, and AI more accessible through problem-solving and interactive learning.",
    topics: [
      "AP and IB STEM Education",
      "Mathematics Enrichment and Competition Preparation",
      "AI Literacy and Workshops",
      "Programming and Computational Thinking",
      "Interactive STEM Learning",
    ],
    foundation: "Teaching Foundation",
    evidence: [
      {
        text: `${bnuTeachingAndResearch.years} years of university teaching and research at ${bnuTeachingAndResearch.institution}.`,
      },
      {
        text: `${annualTeachingPeriodsThreshold}+ annual university teaching periods on average, ${universityCourseCount} university courses, and ${teachingAwards.length} teaching and mentorship award records.`,
        href: "#university-teaching-credentials",
      },
      { text: "Undergraduate and graduate mentorship, including thesis and project supervision." },
    ],
    links: [
      { label: "Explore AI & STEM Education", href: "#stem-education" },
      { label: "View Teaching & Mentorship", href: "#teaching" },
    ],
  },
  {
    id: "software",
    title: "AI-Powered Software Development",
    description:
      "I am interested in applying AI and teaching expertise to interactive education software, using AI-assisted development workflows and machine learning experiments.",
    topics: [
      "Interactive AI Learning Systems",
      "Educational Software Development",
      "AI Agents and Intelligent Workflows",
      "Machine Learning Experiments",
      "AI-Assisted Software Development",
    ],
    foundation: "Practical Projects",
    projects: educationSoftwareProjects,
    links: [{ label: "Explore Projects & Live Demos", href: "#projects" }],
  },
];
