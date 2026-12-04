import { aiExplorer, escapeFromMars, type EducationProject } from "@/data/projects";
import { ProjectEvidence } from "@/components/ProjectEvidence";

interface ProjectRecordProps {
  project: EducationProject;
  curriculumLink: { href: string; label: string };
}

function ProjectRecord({ project, curriculumLink }: ProjectRecordProps) {
  const { id, name, type, creatorCredit, verifiedPublicVersion, status, learningGoals } = project;
  const attribution = [creatorCredit, verifiedPublicVersion && `Public version ${verifiedPublicVersion}`]
    .filter(Boolean).join(" · ");

  return (
    <article id={id} tabIndex={-1} aria-labelledby={`${id}-heading`}
      className="scroll-mt-20 border-t-2 border-scholarly-blue py-5 print:p-3">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h3 id={`${id}-heading`} className="font-serif text-2xl font-medium text-ink-primary">{name}</h3>
          <p className="mt-1 text-sm font-medium text-ink-muted">{type}</p>
        </div>
        {status && <p className="border border-academic-border bg-surface-secondary px-2.5 py-1 text-xs font-semibold text-academic-navy">{status}</p>}
      </div>
      {attribution && <p className="mt-1 text-xs text-ink-muted">{attribution}</p>}
      <p className="mt-3 max-w-[70ch] text-sm leading-relaxed text-ink-muted">{project.description}</p>
      {learningGoals && learningGoals.length > 0 && (
        <div className="mt-4 border-t border-academic-border pt-3">
          <h4 className="font-serif text-lg font-medium text-ink-primary">Learning Design Goals</h4>
          <ul className="mt-2 list-disc space-y-1.5 pl-5 text-sm leading-relaxed text-ink-muted marker:text-academic-navy">
            {learningGoals.map(goal => <li key={goal}>{goal}</li>)}
          </ul>
        </div>
      )}
      <ProjectEvidence evidence={project.evidence} />
      <a href={curriculumLink.href} className="no-print mt-4 inline-block text-sm font-medium underline underline-offset-4">
        {curriculumLink.label}
      </a>
    </article>
  );
}

export function ProjectsSection() {
  return (
    <div className="space-y-5 print:space-y-3">
      <p className="max-w-[70ch] text-sm leading-relaxed text-ink-muted">
        I explore how AI, computing, and mathematics can inform interactive learning software. My{" "}
        <a href="#responsible-ai" className="underline">Responsible AI in Education</a> principles guide this work.
      </p>
      <ProjectRecord project={aiExplorer} curriculumLink={{ href: "#ai-workshops", label: "Explore AI Education & Specialized Workshops" }} />
      <ProjectRecord project={escapeFromMars} curriculumLink={{ href: "#mathematics-enrichment", label: "Explore Mathematics Enrichment & Competitions" }} />
    </div>
  );
}
