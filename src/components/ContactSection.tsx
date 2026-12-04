import { professionalResumePath, professionalWebsite, verifiedProfessionalProfiles } from "@/data/career";
import { currentFocusAreas } from "@/data/currentFocus";
import { profile } from "@/data/profile";

const documents = [
  {
    title: "Academic CV",
    path: profile.cvPath,
    description: "Academic appointments, funded research, university teaching, academic service, and the complete publication record.",
  },
  {
    title: "Professional Resume",
    path: professionalResumePath,
    description: "A two-page summary of research, academic leadership, curriculum development, and STEM education experience.",
  },
];

const collaborationTopics = {
  research: "Educational language models, classroom assessment, and multimodal learning analytics.",
  leadership: "Academic program development, curriculum renewal, and teaching quality assurance.",
  education: "AI workshops, mathematics enrichment, and AP and IB STEM curriculum design.",
  software: "AI-assisted prototyping for interactive learning and educational software.",
};

export function ContactSection() {
  return (
    <div className="space-y-7 text-sm">
      <div className="grid gap-4 sm:grid-cols-2 print:block">
        {documents.map(({ title, path, description }) => (
          <article key={path} className="flex flex-col border-t-2 border-academic-navy bg-surface-secondary p-4 sm:p-5 print:mb-2 print:block print:border-0 print:bg-transparent print:p-0">
            <h3 className="font-serif text-lg font-medium text-ink-primary">{title}</h3>
            <p className="mt-2 flex-1 text-ink-muted print:hidden">{description}</p>
            <span className="hidden font-mono text-[8pt] print:block">{new URL(path, professionalWebsite).href}</span>
            <div className="no-print mt-4 flex flex-wrap items-center gap-x-4 gap-y-1 sm:flex-col sm:items-start">
              <a href={path} target="_blank" rel="noopener noreferrer"
                className="inline-block border border-academic-navy bg-surface-primary px-3 py-2 text-sm font-semibold">
                View {title}
              </a>
              <a href={path} download className="py-2 text-sm font-medium underline">
                Download PDF<span className="sr-only"> ({title})</span>
              </a>
            </div>
          </article>
        ))}
      </div>

      {verifiedProfessionalProfiles.length > 0 && (
        <div className="no-print">
          <h3 className="font-serif text-lg font-medium text-ink-primary">Academic &amp; Professional Profiles</h3>
          <ul className="mt-2 flex flex-wrap gap-x-5 gap-y-2">
            {verifiedProfessionalProfiles.map(({ label, url }) => (
              <li key={url}><a href={url} className="underline">{label}</a></li>
            ))}
          </ul>
        </div>
      )}

      <div className="no-print">
        <h3 className="font-serif text-lg font-medium text-ink-primary">Career &amp; Collaboration Opportunities</h3>
        <dl className="mt-2 grid gap-y-3 border-y border-academic-border py-3 sm:grid-cols-2 sm:gap-x-6">
          {currentFocusAreas.map(({ id, title }) => (
            <div key={id}>
              <dt className="font-medium text-ink-primary">{title}</dt>
              <dd className="text-ink-muted">{collaborationTopics[id]}</dd>
            </div>
          ))}
        </dl>
      </div>

      <div>
        <h3 className="font-serif text-lg font-medium text-ink-primary">Professional Contact</h3>
        <p className="mt-1 text-ink-muted">{profile.location}</p>
        <div className="mt-2 flex flex-wrap items-center gap-x-5 gap-y-2">
          <a href={`mailto:${profile.email}`} className="break-all underline">{profile.email}</a>
          <a href={professionalWebsite} className="underline">Personal academic website</a>
        </div>
      </div>
    </div>
  );
}
