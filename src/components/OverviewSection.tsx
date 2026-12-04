import { CurrentFocus } from "@/components/CurrentFocus";
import { getProfileSummary, profile } from "@/data/profile";
import { principalInvestigatorGrants } from "@/data/research";

export function OverviewSection() {
  const summarySections = getProfileSummary(principalInvestigatorGrants.length);

  return (
    <>
      <CurrentFocus />
      <div className="space-y-6 print:space-y-2">
        {summarySections.map(({ title, paragraphs }) => (
          <div key={title}>
            <h3 className="print-keep-with-next font-serif text-lg font-medium text-ink-primary">
              {title}
            </h3>
            <div className="mt-2 max-w-[74ch] space-y-2.5 text-[15px] leading-relaxed text-ink-primary/95 print:mt-1 print:space-y-1 print:text-[9.25pt] print:leading-[1.36]">
              {paragraphs.map((paragraph) => <p key={paragraph}>{paragraph}</p>)}
            </div>
          </div>
        ))}
      </div>

      {/* Core Research Interests (kept together as one compact unit in print) */}
      <div className="print-atomic mt-8 print:mt-3">
        <h3 className="font-serif text-lg font-medium text-ink-primary">
          Core Research Interests
        </h3>
        <ul className="mt-3 flex flex-wrap gap-2 print:mt-1 print:gap-1">
          {profile.researchInterests.map((interest) => (
            <li
              key={interest}
              className="border border-academic-border bg-surface-secondary px-3 py-1.5 text-xs leading-snug text-ink-primary print:px-1.5 print:py-0.5 print:text-[7.75pt]"
            >
              {interest}
            </li>
          ))}
        </ul>
      </div>

      {/* Appointments & Education Ledger
          Screen: 2-column grid. Print: natural vertical flow (no outer break-inside: avoid)
          so Academic Appointments flows cleanly onto Page 1 without leaving whitespace. */}
      <div className="mt-9 grid grid-cols-1 gap-8 md:grid-cols-2 print:mt-3 print:block print:space-y-3">
        <div className="print-flow">
          <h3 id="academic-appointments" tabIndex={-1} className="print-keep-with-next scroll-mt-20 font-serif text-lg font-medium text-ink-primary">
            Academic Appointments
          </h3>
          <ol className="mt-4 space-y-3.5 border-l border-academic-border pl-4 print:mt-1.5 print:space-y-1 print:pl-3">
            {profile.appointments.map((appt) => (
              <li
                key={appt.id}
                className="relative print:flex print:items-baseline print:justify-between print:gap-4"
              >
                <span className="font-mono text-xs text-academic-navy print:order-2 print:shrink-0 print:text-[8pt]">
                  {appt.period}
                </span>
                <div className="print:order-1">
                  <p className="mt-0.5 text-sm font-semibold text-ink-primary print:mt-0 print:inline print:text-[8.75pt]">
                    {appt.title}
                  </p>
                  <span className="hidden print:inline print:text-[8.25pt] print:text-ink-muted">
                    {" — "}
                  </span>
                  <p className="text-xs leading-relaxed text-ink-muted print:inline print:text-[8.25pt] print:leading-snug">
                    {appt.department}, {appt.institution}
                  </p>
                </div>
              </li>
            ))}
          </ol>
        </div>

        <div className="print-flow">
          <h3 className="print-keep-with-next font-serif text-lg font-medium text-ink-primary">
            Education
          </h3>
          <ol className="mt-4 space-y-3.5 border-l border-academic-border pl-4 print:mt-1.5 print:space-y-1 print:pl-3">
            {profile.education.map((edu) => (
              <li
                key={edu.id}
                className="print:flex print:items-baseline print:justify-between print:gap-4"
              >
                <span className="font-mono text-xs text-academic-navy print:order-2 print:shrink-0 print:text-[8pt]">
                  {edu.period}
                </span>
                <div className="print:order-1">
                  <p className="mt-0.5 text-sm font-semibold text-ink-primary print:mt-0 print:inline print:text-[8.75pt]">
                    {edu.degree}
                  </p>
                  <span className="hidden print:inline print:text-[8.25pt] print:text-ink-muted">
                    {" — "}
                  </span>
                  <p className="text-xs leading-relaxed text-ink-muted print:inline print:text-[8.25pt] print:leading-snug">
                    {edu.institution}, {edu.location}
                    {edu.institutionNote ? ` (${edu.institutionNote})` : ""}
                  </p>
                </div>
              </li>
            ))}
          </ol>
        </div>
      </div>

      {/* Technical & Methodological Competencies (print-cols-2 avoids Chrome Grid slicing) */}
      <div className="mt-9 border-t border-academic-border pt-7 print:mt-3.5 print:pt-2.5">
        <h3 className="print-keep-with-next font-serif text-lg font-medium text-ink-primary">
          Technical Expertise
        </h3>
        <dl className="print-cols-2 mt-4 grid grid-cols-1 gap-x-8 gap-y-3 sm:grid-cols-2 print:mt-2">
          {profile.technicalSkills.map((skill) => (
            <div
              key={skill.id}
              className="border-b border-academic-border/60 pb-2.5 print:pb-1.5"
            >
              <dt className="text-xs font-semibold uppercase tracking-wide text-academic-navy print:text-[7.75pt]">
                {skill.category}
              </dt>
              <dd className="mt-1 text-xs leading-relaxed text-ink-muted print:mt-0.5 print:text-[8pt] print:leading-snug">
                {skill.details}
              </dd>
            </div>
          ))}
        </dl>
      </div>
    </>
  );
}
