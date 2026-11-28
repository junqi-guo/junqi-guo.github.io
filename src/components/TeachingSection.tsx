import {
  classAdvisingNotes,
  graduateAdvisees,
  graduateCourses,
  graduateSupervisionSummary,
  teachingAwards,
  teachingReformProjects,
  teachingSummary,
  undergraduateCourses,
  undergraduateSupervisionSummary,
  undergraduateThesisAdvisees,
} from "@/data/teaching";
import { K12OutreachAccordion } from "./K12OutreachAccordion";

export function TeachingSection() {
  const provincialAwards = teachingAwards.filter(
    (a) => a.level === "Provincial- and Ministerial-Level Award"
  );
  const universityAwards = teachingAwards.filter(
    (a) => a.level === "University-Level Award"
  );
  const leadUniversityAwards = universityAwards.slice(0, 2);
  const restUniversityAwards = universityAwards.slice(2);

  const leadUndergradTheses = undergraduateThesisAdvisees.slice(0, 2);
  const restUndergradTheses = undergraduateThesisAdvisees.slice(2);

  return (
    <section
      id="teaching"
      className="scroll-mt-20 border-b border-academic-border py-14"
    >
      <div className="print-keep-with-next mb-6 flex items-baseline justify-between gap-4 border-b border-academic-border pb-3 print:mb-2.5 print:pb-1">
        <h2 className="font-serif text-2xl font-medium text-ink-primary sm:text-[1.75rem]">
          Teaching, Curriculum &amp; Mentorship
        </h2>
        <span className="font-mono text-xs text-ink-muted">04</span>
      </div>

      <p className="print-keep-with-next text-[15px] leading-relaxed text-ink-primary/95 print:text-[9.25pt] print:leading-[1.38]">
        {teachingSummary}
      </p>

      {/* University Courses Taught */}
      <div className="mt-10 space-y-8 print:mt-3.5 print:space-y-3.5">
        <div>
          <div className="print-keep-with-next mb-3 flex items-baseline justify-between gap-2 print:mb-1">
            <h3 className="font-serif text-lg font-medium text-ink-primary">
              Undergraduate Courses Taught
            </h3>
            <span className="font-mono text-xs text-ink-muted print:text-[8pt]">
              {undergraduateCourses.length} Courses
            </span>
          </div>
          <div className="overflow-x-auto border border-academic-border">
            <table className="w-full border-collapse text-left text-sm">
              <thead>
                <tr className="border-b border-academic-border bg-surface-secondary font-mono text-[11px] uppercase tracking-wider text-ink-muted">
                  <th className="px-4 py-2.5 font-medium">Years</th>
                  <th className="px-4 py-2.5 font-medium">Course</th>
                  <th className="px-4 py-2.5 font-medium">Scope &amp; Focus</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-academic-border bg-surface-primary">
                {undergraduateCourses.map((course) => (
                  <tr key={course.id} className="align-top">
                    <td className="whitespace-nowrap px-4 py-3 font-mono text-xs text-academic-navy">
                      {course.years}
                    </td>
                    <td className="px-4 py-3 font-medium text-ink-primary">
                      {course.title}
                    </td>
                    <td className="px-4 py-3 text-xs leading-relaxed text-ink-muted">
                      {course.scope}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div>
          <div className="print-keep-with-next mb-3 flex items-baseline justify-between gap-2 print:mb-1">
            <h3 className="font-serif text-lg font-medium text-ink-primary">
              Graduate Courses Taught
            </h3>
            <span className="font-mono text-xs text-ink-muted print:text-[8pt]">
              {graduateCourses.length} Courses
            </span>
          </div>
          <div className="overflow-x-auto border border-academic-border">
            <table className="w-full border-collapse text-left text-sm">
              <thead>
                <tr className="border-b border-academic-border bg-surface-secondary font-mono text-[11px] uppercase tracking-wider text-ink-muted">
                  <th className="px-4 py-2.5 font-medium">Years</th>
                  <th className="px-4 py-2.5 font-medium">Course</th>
                  <th className="px-4 py-2.5 font-medium">Scope &amp; Focus</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-academic-border bg-surface-primary">
                {graduateCourses.map((course) => (
                  <tr key={course.id} className="align-top">
                    <td className="whitespace-nowrap px-4 py-3 font-mono text-xs text-academic-navy">
                      {course.years}
                    </td>
                    <td className="px-4 py-3 font-medium text-ink-primary">
                      {course.title}
                    </td>
                    <td className="px-4 py-3 text-xs leading-relaxed text-ink-muted">
                      {course.scope}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Selected Teaching Awards & Honors */}
      <div className="mt-12 print:mt-4">
        <div className="print-keep-with-next flex flex-wrap items-baseline justify-between gap-2">
          <h3 className="font-serif text-lg font-medium text-ink-primary">
            Selected Teaching Awards &amp; Honors
          </h3>
          <span className="font-mono text-xs text-ink-muted print:text-[8pt]">
            {provincialAwards.length} Provincial/Ministerial ·{" "}
            {universityAwards.length} University-Level
          </span>
        </div>

        {/* Highlighted Provincial & Ministerial Awards */}
        <div className="print-atomic mt-4 border-l-2 border-academic-navy bg-surface-secondary/70 p-5 print:mt-1.5 print:bg-transparent print:py-1.5 print:pr-2 print:pl-3">
          <h4 className="print-keep-with-next font-mono text-xs font-semibold uppercase tracking-wider text-academic-navy print:text-[7.75pt]">
            Provincial- and Ministerial-Level Awards
          </h4>
          <ul className="mt-3 space-y-2.5 print:mt-1 print:space-y-1">
            {provincialAwards.map((award) => (
              <li
                key={award.id}
                className="flex flex-col justify-between gap-1 text-sm sm:flex-row sm:items-baseline print:flex-row print:items-baseline print:text-[8.5pt]"
              >
                <span className="font-medium text-ink-primary">
                  {award.title}
                  {award.issuer ? (
                    <span className="font-normal text-ink-muted">
                      {" "}
                      — {award.issuer}
                    </span>
                  ) : null}
                </span>
                <span className="shrink-0 font-mono text-xs font-medium text-academic-navy print:text-[8pt]">
                  {award.years}
                </span>
              </li>
            ))}
          </ul>
        </div>

        {/* University-Level Awards (lead group guarantees heading never orphans) */}
        <div className="mt-5 print:mt-3">
          <div className="print-lead-group">
            <h4 className="print-keep-with-next mb-2.5 font-mono text-xs font-semibold uppercase tracking-wider text-ink-muted print:mb-1 print:text-[7.75pt]">
              University-Level Teaching &amp; Advising Honors
            </h4>
            <ul
              className={`divide-y divide-academic-border border-t border-academic-border ${
                restUniversityAwards.length === 0 ? "border-b" : ""
              }`}
            >
              {leadUniversityAwards.map((award) => (
                <li
                  key={award.id}
                  className="flex flex-col justify-between gap-1 py-2.5 text-sm sm:flex-row sm:items-baseline print:flex-row print:items-baseline print:py-1.25 print:text-[8.5pt]"
                >
                  <span className="text-ink-primary/95">{award.title}</span>
                  <span className="shrink-0 font-mono text-xs text-ink-muted print:text-[8pt]">
                    {award.years}
                  </span>
                </li>
              ))}
            </ul>
          </div>

          {restUniversityAwards.length > 0 && (
            <ul className="divide-y divide-academic-border border-y border-academic-border">
              {restUniversityAwards.map((award) => (
                <li
                  key={award.id}
                  className="flex flex-col justify-between gap-1 py-2.5 text-sm sm:flex-row sm:items-baseline print:flex-row print:items-baseline print:py-1.25 print:text-[8.5pt]"
                >
                  <span className="text-ink-primary/95">{award.title}</span>
                  <span className="shrink-0 font-mono text-xs text-ink-muted print:text-[8pt]">
                    {award.years}
                  </span>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>

      {/* Teaching Reform and Curriculum Development Projects */}
      <div className="mt-12 print:mt-4">
        <h3 className="print-keep-with-next font-serif text-lg font-medium text-ink-primary">
          Teaching Reform &amp; Curriculum Development Projects
        </h3>
        <div className="mt-4 overflow-x-auto border border-academic-border print:mt-1.5">
          <table className="w-full border-collapse text-left text-sm">
            <thead>
              <tr className="border-b border-academic-border bg-surface-secondary font-mono text-[11px] uppercase tracking-wider text-ink-muted">
                <th className="px-4 py-2.5 font-medium">Period</th>
                <th className="px-4 py-2.5 font-medium">
                  Project &amp; Classification
                </th>
                <th className="px-4 py-2.5 font-medium">Role</th>
                <th className="px-4 py-2.5 text-right font-medium">Funding</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-academic-border bg-surface-primary">
              {teachingReformProjects.map((proj) => (
                <tr key={proj.id} className="align-top">
                  <td className="whitespace-nowrap px-4 py-3 font-mono text-xs text-academic-navy">
                    {proj.period}
                  </td>
                  <td className="px-4 py-3">
                    <p className="font-medium text-ink-primary">
                      {proj.project}
                    </p>
                    <p className="mt-0.5 text-xs text-ink-muted">
                      {proj.levelSource}
                    </p>
                  </td>
                  <td className="whitespace-nowrap px-4 py-3 text-xs text-ink-muted">
                    {proj.role}
                  </td>
                  <td className="whitespace-nowrap px-4 py-3 text-right font-mono text-xs text-ink-primary">
                    {proj.funding}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Student Advising and Mentorship */}
      <div className="mt-12 space-y-8 print:mt-4 print:space-y-3.5">
        <div>
          <div className="print-keep-with-next">
            <h3 className="print-keep-with-next font-serif text-lg font-medium text-ink-primary">
              Graduate Supervision (18 Master&apos;s Students)
            </h3>
            <p className="print-keep-with-next mt-2 text-sm leading-relaxed text-ink-muted print:mt-1 print:text-[8.5pt] print:leading-[1.36]">
              {graduateSupervisionSummary}
            </p>
          </div>
          {/* print-cols-3 prevents Chrome from slicing CSS Grid cards across pages */}
          <div className="print-cols-3 mt-4 grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3 print:mt-2">
            {graduateAdvisees.map((student) => (
              <div
                key={student.name}
                className="border border-academic-border bg-surface-primary px-3.5 py-2.5 print:px-2 print:py-1.25"
              >
                <p className="text-sm font-medium text-ink-primary print:text-[8.25pt]">
                  {student.name}{" "}
                  <span className="font-mono text-[11px] font-normal text-ink-muted print:text-[7.25pt]">
                    ({student.degree})
                  </span>
                </p>
                {student.distinction && (
                  <p className="mt-0.5 text-[11px] text-academic-navy print:text-[7.25pt]">
                    {student.distinction}
                  </p>
                )}
              </div>
            ))}
          </div>
        </div>

        {/* Undergraduate Thesis Supervision (lead group keeps heading + intro + first 2 theses together) */}
        <div>
          <div className="print-lead-group">
            <h3 className="print-keep-with-next font-serif text-lg font-medium text-ink-primary">
              Undergraduate Thesis &amp; Capstone Supervision (
              {undergraduateThesisAdvisees.length} Award-Winning Theses)
            </h3>
            <p className="print-keep-with-next mt-2 text-sm leading-relaxed text-ink-muted print:mt-1 print:text-[8.5pt] print:leading-[1.36]">
              {undergraduateSupervisionSummary}
            </p>
            <ul
              className={`mt-4 divide-y divide-academic-border border-t border-academic-border print:mt-1.5 ${
                restUndergradTheses.length === 0 ? "border-b" : ""
              }`}
            >
              {leadUndergradTheses.map((item) => (
                <li
                  key={`${item.name}-${item.thesisTitle}`}
                  className="py-3 text-sm print:py-1.25 print:text-[8.5pt]"
                >
                  <div className="flex flex-col justify-between gap-1 sm:flex-row sm:items-baseline print:flex-row print:items-baseline">
                    <p className="text-ink-primary">
                      <span className="font-semibold">{item.name}</span> —{" "}
                      {item.thesisTitle}
                    </p>
                    <span className="shrink-0 font-mono text-[11px] text-academic-navy print:text-[7.5pt]">
                      {item.distinction}
                    </span>
                  </div>
                </li>
              ))}
            </ul>
          </div>

          {restUndergradTheses.length > 0 && (
            <ul className="divide-y divide-academic-border border-y border-academic-border">
              {restUndergradTheses.map((item) => (
                <li
                  key={`${item.name}-${item.thesisTitle}`}
                  className="py-3 text-sm print:py-1.25 print:text-[8.5pt]"
                >
                  <div className="flex flex-col justify-between gap-1 sm:flex-row sm:items-baseline print:flex-row print:items-baseline">
                    <p className="text-ink-primary">
                      <span className="font-semibold">{item.name}</span> —{" "}
                      {item.thesisTitle}
                    </p>
                    <span className="shrink-0 font-mono text-[11px] text-academic-navy print:text-[7.5pt]">
                      {item.distinction}
                    </span>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </div>

        <div className="print-atomic border-l-2 border-academic-border pl-4 print:pl-3">
          <h3 className="print-keep-with-next font-serif text-base font-medium text-ink-primary">
            Class Advising &amp; Student Development
          </h3>
          <ul className="mt-2 space-y-1.5 text-sm text-ink-muted print:mt-1 print:space-y-1 print:text-[8.5pt]">
            {classAdvisingNotes.map((note, idx) => (
              <li key={idx}>{note}</li>
            ))}
          </ul>
        </div>
      </div>

      {/* Collapsible/Tabbed North American K-12 AP/IB & STEM Outreach */}
      <K12OutreachAccordion />
    </section>
  );
}
