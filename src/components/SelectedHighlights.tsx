import {
  undergraduateProgramEstablishments,
  viceDeanAppointment,
} from "@/data/leadership";
import { annualTeachingPeriodsThreshold, bnuTeachingAndResearch } from "@/data/profile";
import { conferencePapers, journalArticles, publications } from "@/data/publications";
import { classroomAssessmentRecognition } from "@/data/research";
import { teachingAwards } from "@/data/teaching";

const highlightGroups = [
  {
    label: "Research & Impact",
    highlights: [
      {
        value: publications.length,
        title: "Academic Publications",
        context: `${journalArticles.length} journal and ${conferencePapers.length} conference publications.`,
        target: "#publications",
      },
      {
        value: `1 of ${classroomAssessmentRecognition.inauguralCaseCount}`,
        title: "AI in Higher Education Exemplary Cases",
        context: `Research team led by Junqi Guo · ${classroomAssessmentRecognition.selectingBody} · ${classroomAssessmentRecognition.year}`,
        target: `#${classroomAssessmentRecognition.id}`,
      },
    ],
  },
  {
    label: "Academic Leadership",
    highlights: [
      {
        value: viceDeanAppointment.period,
        title: viceDeanAppointment.role,
        context: `${viceDeanAppointment.faculty}, ${viceDeanAppointment.organization}.`,
        target: `#${viceDeanAppointment.id}`,
      },
      {
        value: undergraduateProgramEstablishments.count,
        title: "Undergraduate Program Establishments",
        context: undergraduateProgramEstablishments.scope,
        target: `#${undergraduateProgramEstablishments.detailId}`,
      },
    ],
  },
  {
    label: "Teaching & Education",
    highlights: [
      {
        value: `${annualTeachingPeriodsThreshold}+`,
        title: "Annual University Teaching Periods",
        context: `Average at ${bnuTeachingAndResearch.institution}.`,
        target: "#teaching",
      },
      {
        value: teachingAwards.length,
        title: "Teaching & Mentorship Award Records",
        context: "Teaching and student mentorship achievements.",
        target: "#teaching-awards",
      },
    ],
  },
];

export function SelectedHighlights() {
  return (
    <section aria-labelledby="selected-highlights" className="mb-10 mt-8 border-t border-academic-border pt-5 print:hidden">
      <h2 id="selected-highlights" className="mb-5 font-serif text-[1.65rem] font-normal text-ink-primary">
        Selected Highlights
      </h2>
      <div className="grid gap-5 md:grid-cols-3">
        {highlightGroups.map(({ label, highlights }) => (
          <div key={label} className="grid min-w-0 grid-rows-[auto_1fr] gap-2">
            <h3 className="border-b-2 border-muted-gold pb-2 font-sans text-[13px] font-semibold text-academic-navy">
              {label}
            </h3>
            <ul className="grid gap-2.5 min-[380px]:grid-cols-2 md:auto-rows-fr md:grid-cols-1">
              {highlights.map(({ value, title, context, target }) => (
                <li key={title} className="min-w-0">
                  <a
                    href={target}
                    className="group block h-full border-b border-academic-border bg-white py-3 no-underline hover:border-academic-navy hover:bg-surface-secondary/60"
                  >
                    <p className="font-serif text-[1.75rem] font-normal leading-tight tracking-tight text-academic-navy">
                      {value}
                    </p>
                    <h4 className="mt-1 text-sm font-sans font-semibold leading-snug text-ink-primary group-hover:underline group-focus-visible:underline">
                      {title}
                    </h4>
                    <p className="mt-1.5 text-xs leading-relaxed text-ink-muted">{context}</p>
                  </a>
                </li>
              ))}
            </ul>
          </div>
        ))}
      </div>
    </section>
  );
}
