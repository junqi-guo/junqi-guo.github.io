// Array order is the reading order for the page and both menus.
const registry = [
  { id: "overview", label: "About & Current Focus", enabled: true },
  { id: "research", label: "Research & Impact", enabled: true },
  { id: "leadership", label: "Academic Leadership", enabled: true },
  { id: "teaching", label: "Teaching & Mentorship", enabled: true },
  { id: "stem-education", label: "AI & STEM Education", enabled: true },
  { id: "projects", label: "Projects & Live Demos", enabled: true },
  { id: "publications", label: "Publications", enabled: true },
  { id: "service", label: "Academic Service", enabled: true },
  { id: "cv-contact", label: "CV & Contact", enabled: true },
] as const;

export type SectionId = (typeof registry)[number]["id"];
export const sections = registry.filter((section) => section.enabled);
