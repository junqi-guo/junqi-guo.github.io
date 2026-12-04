import { bnuTeachingAndResearch } from "@/data/profile";
import { TeachingExpertise } from "./TeachingExpertise";
import {
  classAdvisingNotes,
  graduateCourses,
  graduateSupervision,
  teachingAwardRoles,
  teachingAwards,
  teachingReformProjects,
  teachingSummary,
  undergraduateCourses,
  universityCourseCount,
  undergraduateSupervisionSummary,
  undergraduateThesisOutcomes,
  type TeachingAward,
} from "@/data/teaching";

function AwardTitle({ award }: { award: TeachingAward }) {
  return (
    <div>
      <p className="font-medium text-ink-primary">{award.title}</p>
      <p className="text-xs text-ink-muted print:text-[7.75pt]">
        {teachingAwardRoles[award.id]}{award.issuer && ` · ${award.issuer}`}
      </p>
    </div>
  );
}

export function TeachingSection() {
  const [graduateClassAdvising, ...undergraduateClassAdvising] = classAdvisingNotes;
  const provincialAwards = teachingAwards.filter(
    (a) => a.level === "Provincial- and Ministerial-Level Award"
  );
  const universityAwards = teachingAwards.filter(
    (a) => a.level === "University-Level Award"
  );
  const leadUniversityAwards = universityAwards.slice(0, 2);
  const restUniversityAwards = universityAwards.slice(2);

  const leadUndergradTheses = undergraduateThesisOutcomes.slice(0, 2);
  const restUndergradTheses = undergraduateThesisOutcomes.slice(2);

  return (
    <>
      <div>
        <h3 id="university-teaching-credentials" tabIndex={-1} className="print-keep-with-next scroll-mt-20 font-serif text-xl font-medium text-ink-primary">
          University Teaching Credentials
        </h3>
        <p className="mt-2 text-[15px] leading-relaxed text-ink-primary/95 print:text-[9.25pt]">
          I spent {bnuTeachingAndResearch.years} years in university teaching and research at {bnuTeachingAndResearch.institution} ({bnuTeachingAndResearch.period}). My record includes {universityCourseCount} university courses, {teachingAwards.length} teaching and mentorship award records, curriculum development, and undergraduate and graduate mentorship.
        </p>
        <p className="mt-2 text-sm leading-relaxed text-ink-muted print:text-[9.25pt]">
          {teachingSummary}
        </p>
        <div className="no-print mt-3 flex flex-wrap gap-x-4 gap-y-1 border-b border-academic-border pb-3 text-sm font-medium">
          <a href="#teaching-innovation-projects" className="underline">Curriculum innovation projects</a>
          <a href="#graduate-supervision" className="underline">Graduate supervision</a>
          <a href="#teaching-awards" className="underline">Teaching and mentorship recognition</a>
        </div>
      </div>

      <TeachingExpertise />

      {/* University Courses Taught */}
      <div className="mt-10 space-y-8 print:mt-3.5 print:space-y-3.5">
        <h3 id="university-courses" tabIndex={-1} className="print-keep-with-next scroll-mt-20 font-serif text-xl font-medium text-ink-primary">
          University Courses Taught
        </h3>
        <p className="text-xs text-ink-muted sm:hidden print:hidden">Swipe across a wide table, or focus it and use the arrow keys.</p>
        <div>
          <div className="print-keep-with-next mb-3 flex items-baseline justify-between gap-2 print:mb-1">
            <h4 className="font-serif text-lg font-medium text-ink-primary">
              Undergraduate Courses Taught
            </h4>
            <span className="font-mono text-xs text-ink-muted print:text-[8pt]">
              {undergraduateCourses.length} Courses
            </span>
          </div>
          <div tabIndex={0} role="region" aria-label="Undergraduate university courses" className="overflow-x-auto border border-academic-border">
            <table className="w-full min-w-[35rem] border-collapse text-left text-sm print:min-w-0">
              <thead>
                <tr className="border-b border-academic-border bg-surface-secondary font-mono text-[11px] uppercase tracking-wider text-ink-muted">
                  <th className="px-4 py-2.5 font-medium">Years</th>
                  <th className="px-4 py-2.5 font-medium">Course</th>
                  <th className="px-4 py-2.5 font-medium">Course Focus</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-academic-border bg-surface-primary">
                {undergraduateCourses.map((course) => (
                  <tr key={course.id} id={course.id} tabIndex={-1} className="scroll-mt-20 align-top">
                    <td className="whitespace-nowrap px-4 py-3 font-mono text-xs text-academic-navy">
                      {course.years}
                    </td>
                    <td className="px-4 py-3 font-medium text-ink-primary">
                      {course.title}
                    </td>
                    <td className="px-4 py-3 text-[13px] leading-relaxed text-ink-muted">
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
            <h4 className="font-serif text-lg font-medium text-ink-primary">
              Graduate Courses Taught
            </h4>
            <span className="font-mono text-xs text-ink-muted print:text-[8pt]">
              {graduateCourses.length} Courses
            </span>
          </div>
          <div tabIndex={0} role="region" aria-label="Graduate university courses" className="overflow-x-auto border border-academic-border">
            <table className="w-full min-w-[35rem] border-collapse text-left text-sm print:min-w-0">
              <thead>
                <tr className="border-b border-academic-border bg-surface-secondary font-mono text-[11px] uppercase tracking-wider text-ink-muted">
                  <th className="px-4 py-2.5 font-medium">Years</th>
                  <th className="px-4 py-2.5 font-medium">Course</th>
                  <th className="px-4 py-2.5 font-medium">Course Focus</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-academic-border bg-surface-primary">
                {graduateCourses.map((course) => (
                  <tr key={course.id} id={course.id} tabIndex={-1} className="scroll-mt-20 align-top">
                    <td className="whitespace-nowrap px-4 py-3 font-mono text-xs text-academic-navy">
                      {course.years}
                    </td>
                    <td className="px-4 py-3 font-medium text-ink-primary">
                      {course.title}
                    </td>
                    <td className="px-4 py-3 text-[13px] leading-relaxed text-ink-muted">
                      {course.scope}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Teaching Reform and Curriculum Development Projects */}
      <div className="mt-12 print:mt-4">
        <h3 className="print-keep-with-next font-serif text-lg font-medium text-ink-primary">
          Teaching Philosophy &amp; Educational Innovation
        </h3>
        <p className="mt-2 text-sm leading-relaxed text-ink-muted">I value conceptual understanding, problem-solving, and testing ideas through practical work. My approach draws on research and curriculum development. The documented projects below illustrate how I have applied educational technology and curriculum design.</p>
        <h4 id="teaching-innovation-projects" tabIndex={-1} className="mt-4 scroll-mt-20 font-serif text-base font-medium text-ink-primary">Curriculum and Instructional Innovation Projects</h4>
        <div tabIndex={0} role="region" aria-label="Curriculum and instructional innovation projects" className="mt-4 overflow-x-auto border border-academic-border print:mt-1.5">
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
            <h3 id="graduate-supervision" tabIndex={-1} className="print-keep-with-next scroll-mt-20 font-serif text-lg font-medium text-ink-primary">
              Graduate Supervision &amp; Mentorship
            </h3>
            <p className="print-keep-with-next mt-2 text-sm leading-relaxed text-ink-muted print:mt-1 print:text-[8.5pt] print:leading-[1.36]">
              {graduateSupervision.summary} {graduateSupervision.thesisHonours} of the documented theses received college-level recognition.
            </p>
            <p className="mt-2 text-sm text-ink-muted">{graduateClassAdvising}</p>
          </div>
        </div>
      </div>

      <div className="mt-12 space-y-6 print:mt-4 print:space-y-3">
        <h3 className="print-keep-with-next font-serif text-lg font-medium text-ink-primary">Undergraduate Mentorship</h3>
        {/* Undergraduate Thesis Supervision (lead group keeps heading + intro + first 2 theses together) */}
        <div>
          <div className="print-lead-group">
            <h4 className="print-keep-with-next font-serif text-lg font-medium text-ink-primary">
              Undergraduate Thesis &amp; Capstone Supervision (
              {undergraduateThesisOutcomes.length} Award-Winning Theses)
            </h4>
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
                  key={item.topic}
                  className="py-3 text-sm print:py-1.25 print:text-[8.5pt]"
                >
                  <div className="flex flex-col justify-between gap-1 sm:flex-row sm:items-baseline print:flex-row print:items-baseline">
                    <p className="text-ink-primary">{item.topic}</p>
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
                  key={item.topic}
                  className="py-3 text-sm print:py-1.25 print:text-[8.5pt]"
                >
                  <div className="flex flex-col justify-between gap-1 sm:flex-row sm:items-baseline print:flex-row print:items-baseline">
                    <p className="text-ink-primary">{item.topic}</p>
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
          <h4 className="print-keep-with-next font-serif text-base font-medium text-ink-primary">
            Class Advising &amp; Student Development
          </h4>
          <ul className="mt-2 space-y-1.5 text-sm text-ink-muted print:mt-1 print:space-y-1 print:text-[8.5pt]">
            {undergraduateClassAdvising.map((note, idx) => (
              <li key={idx}>{note}</li>
            ))}
          </ul>
        </div>
      </div>

      {/* Selected Teaching Awards & Honors */}
      <div className="mt-12 print:mt-4">
        <div className="print-keep-with-next flex flex-wrap items-baseline justify-between gap-2">
          <h3 id="teaching-awards" tabIndex={-1} className="scroll-mt-20 font-serif text-lg font-medium text-ink-primary">
            Teaching &amp; Mentorship Awards
          </h3>
          <span className="font-mono text-xs text-ink-muted print:text-[8pt]">
            {provincialAwards.length} Provincial/Ministerial ·{" "}
            {universityAwards.length} University-Level
          </span>
        </div>

        <p className="mt-2 text-sm text-ink-muted">These records include teaching awards, mentorship recognition, and student achievements under supervision.</p>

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
                <AwardTitle award={award} />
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
              University-Level Teaching and Advising Honours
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
                  <AwardTitle award={award} />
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
                <AwardTitle award={award} />
                  <span className="shrink-0 font-mono text-xs text-ink-muted print:text-[8pt]">
                    {award.years}
                  </span>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>
    </>
  );
}
