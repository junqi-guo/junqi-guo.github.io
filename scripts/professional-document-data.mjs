import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import ts from "typescript";

const sourceRoot = fileURLToPath(new URL("../src/", import.meta.url));
const modules = new Map();

function load(file) {
  if (modules.has(file)) return modules.get(file).exports;
  const source = fs.readFileSync(file, "utf8");
  const { outputText } = ts.transpileModule(source, {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 },
  });
  const loaded = { exports: {} };
  modules.set(file, loaded);
  const localRequire = (specifier) => load(path.resolve(
    specifier.startsWith("@/") ? sourceRoot : path.dirname(file),
    `${specifier.replace(/^@\//, "")}.ts`,
  ));
  new Function("require", "exports", "module", outputText)(localRequire, loaded.exports, loaded);
  return loaded.exports;
}

const read = (file) => load(path.join(sourceRoot, `${file}.ts`));
const { profile, annualTeachingPeriodsThreshold, bnuTeachingAndResearch } = read("data/profile");
const { professionalWebsite, professionalResumePath, verifiedProfessionalProfiles } = read("data/career");
const { leadershipRoles, undergraduateProgramEstablishments } = read("data/leadership");
const { appliedImpactCases, classroomAssessmentRecognition, fundedGrants, principalInvestigatorGrants,
  researchContributions, educationalAiResearchInterests } = read("data/research");
const { teachingAwards, teachingAwardRoles, teachingReformProjects, undergraduateCourses, graduateCourses,
  graduateSupervision, undergraduateThesisOutcomes, classAdvisingNotes } = read("data/teaching");
const { journalArticles, conferencePapers } = read("data/publications");
const { selectedPublications } = read("data/selectedPublications");
const { displayPublicationAuthor, normalizePublicationDoi, publicationDoiUrl } = read("lib/publicationCitation");
const { publicationMetricLabels } = read("lib/publicationDiscovery");

function citations(records, prefix) {
  return records.map((pub, index) => ({
    ...pub,
    code: `${prefix}${index + 1}`,
    authors: pub.authors.map(displayPublicationAuthor),
    doi: normalizePublicationDoi(pub.doi),
    doiUrl: publicationDoiUrl(pub.doi),
    metrics: publicationMetricLabels(pub),
  }));
}

process.stdout.write(JSON.stringify({
  identity: {
    name: profile.displayName,
    subtitle: profile.subtitle,
    formerRole: profile.formerRole,
    location: profile.location,
    email: profile.email,
    website: professionalWebsite,
    profiles: verifiedProfessionalProfiles,
    cvFilename: profile.cvPath.slice(1),
    resumeFilename: professionalResumePath.slice(1),
  },
  appointmentYears: bnuTeachingAndResearch,
  education: profile.education.map(({ degree, institution, period }) => ({ degree, institution, period })),
  appointments: profile.appointments,
  focus: read("data/currentFocus").currentFocusAreas.map(({ title }) => title),
  leadershipRoles,
  campuses: undergraduateProgramEstablishments.campuses,
  programCount: undergraduateProgramEstablishments.count,
  classroomCase: appliedImpactCases.find(({ id }) => id === classroomAssessmentRecognition.id),
  researchContributions,
  researchInterests: educationalAiResearchInterests,
  fundedGrants,
  piCount: principalInvestigatorGrants.length,
  teachingPeriods: annualTeachingPeriodsThreshold,
  courses: [...undergraduateCourses, ...graduateCourses],
  awards: teachingAwards.map((award) => ({ ...award, role: teachingAwardRoles[award.id] })),
  teachingReformProjects,
  mentoring: {
    graduateCount: graduateSupervision.total,
    graduateThesesRecognized: graduateSupervision.thesisHonours,
    undergraduateThesesRecognized: undergraduateThesisOutcomes.length,
    classAdvisingNotes,
  },
  aiExplorerStatus: read("data/projects").aiExplorer.status,
  releasedEducationProject: (() => {
    const { name, status, creatorCredit, evidence } = read("data/projects").escapeFromMars;
    return { name, status, creatorCredit, demoUrl: evidence.demoUrl, audience: "Grades 7–9", metrics: evidence.metrics };
  })(),
  journal: citations(journalArticles, "J"),
  conference: citations(conferencePapers, "C"),
  selectedIds: selectedPublications.map(({ id }) => id),
  serviceEntries: read("data/service").serviceEntries,
}));
