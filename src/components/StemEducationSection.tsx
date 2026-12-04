import type { ReactNode } from "react";
import { aiExplorer, escapeFromMars, type EducationProject } from "@/data/projects";
import { annualTeachingPeriodsThreshold, bnuTeachingAndResearch } from "@/data/profile";
import { careerKickstartCourses, collaborationAreas, sampleWorkshops } from "@/data/stemCurriculum";
import { k12StemOutreach, teachingAwards, universityCourseCount } from "@/data/teaching";

const [cnnWorkshop, transformerWorkshop, programmingWorkshop] = sampleWorkshops;
const subjectOrder = ["Mathematics", "Physics", "Computer Science"];
const subjects = [...k12StemOutreach.apIbSubjects].sort(
  (a, b) => subjectOrder.indexOf(a.subject) - subjectOrder.indexOf(b.subject),
);
const textLink = "font-medium text-academic-navy underline underline-offset-4";

function CurriculumDirection({ id, title, children }: { id: string; title: string; children: ReactNode }) {
  return (
    <details id={id} tabIndex={-1} open className="scroll-mt-20 border-t-2 border-scholarly-blue print:break-inside-auto">
      <summary className="cursor-pointer bg-surface-secondary px-4 py-3 text-academic-navy print:bg-transparent">
        <h4 className="ml-1 inline font-serif text-lg font-medium">{title}</h4>
      </summary>
      <div className="space-y-4 py-4 sm:px-4 text-sm leading-relaxed text-ink-muted print:p-2">
        {children}
      </div>
    </details>
  );
}

function SampleWorkshop({ workshop }: { workshop: (typeof sampleWorkshops)[number] }) {
  return (
    <article className="border-l-2 border-muted-gold pl-4 print-atomic print:p-2">
      <h6 className="font-serif text-base font-medium text-ink-primary">{workshop.title}</h6>
      <dl className="mt-2 space-y-2 print:space-y-1">
        <div>
          <dt className="font-semibold text-ink-primary">Learning objectives</dt>
          <dd>{workshop.objectives}</dd>
        </div>
        <div>
          <dt className="font-semibold text-ink-primary">Hands-on activity</dt>
          <dd>{workshop.activity}</dd>
        </div>
        <div>
          <dt className="font-semibold text-ink-primary">Extension</dt>
          <dd>{workshop.extension}</dd>
        </div>
      </dl>
    </article>
  );
}

function ProjectNote({ project, detailLink }: { project: EducationProject; detailLink?: boolean }) {
  return (
    <div className="border-l-2 border-academic-navy bg-surface-secondary px-4 py-3 print-atomic print:py-1">
      <h5 className="font-serif text-base font-medium text-ink-primary">{project.name}</h5>
      <p className="mt-1 text-xs font-medium text-academic-navy">
        {project.type}{project.status && ` · ${project.status}`}
      </p>
      {project.creatorCredit && (
        <p className="mt-1 text-xs text-ink-muted">{project.creatorCredit}</p>
      )}
      <p className="mt-1">{project.description}</p>
      {detailLink && (
        <a href={`#${project.id}`} className={`mt-2 inline-block ${textLink}`}>View {project.name} project details</a>
      )}
    </div>
  );
}

export function StemEducationSection() {
  return (
    <>
      <div>
        <h3 className="print-keep-with-next font-serif text-xl font-medium text-ink-primary">Academic &amp; Teaching Foundation</h3>
        <p className="mt-2 max-w-[72ch] text-sm leading-relaxed text-ink-muted">
          I draw on computer science, electrical engineering, and interdisciplinary STEM expertise to design AI and STEM learning experiences. That foundation includes {bnuTeachingAndResearch.years} years of university teaching and research, a workload averaging more than {annualTeachingPeriodsThreshold} university teaching periods per year, {universityCourseCount} university courses, and {teachingAwards.length} teaching and mentorship award records.
        </p>
        <div className="mt-3 flex flex-wrap gap-x-5 gap-y-2 text-sm">
          <a href="#teaching" className={textLink}>Explore Teaching &amp; Mentorship</a>
          <a href="#teaching-expertise" className={textLink}>View CS &amp; EE Teaching Expertise</a>
        </div>
      </div>

      <div className="mt-9 print:mt-4">
        <h3 className="print-keep-with-next font-serif text-xl font-medium text-ink-primary">AI &amp; STEM Curriculum Design</h3>
        <p className="mt-2 text-sm leading-relaxed text-ink-muted">Proposed learning pathways and workshops for secondary and enrichment settings.</p>
        <div id="k12-outreach-panel" className="mt-4 space-y-4 print:space-y-2">
          <CurriculumDirection id="ai-workshops" title="AI Education & Specialized Workshops">
            <div>
              <h5 className="font-serif text-base font-medium text-ink-primary">AI Foundations</h5>
              <p>Explore symbolic AI and machine learning as different approaches. Study neural networks and deep learning through computer vision and natural language processing. Use mathematical models and visual examples to explain generative AI and large language models, and critically evaluate AI-generated outputs.</p>
            </div>
            <p>{k12StemOutreach.secondaryLecturesIntro}</p>
            <div>
              <h5 className="mb-2 font-serif text-base font-medium text-ink-primary">Sample Workshops</h5>
              <div className="grid gap-3 md:grid-cols-2 print:gap-2">
                <SampleWorkshop workshop={cnnWorkshop} />
                <SampleWorkshop workshop={transformerWorkshop} />
              </div>
            </div>
            <ProjectNote project={aiExplorer} detailLink />
          </CurriculumDirection>

          <CurriculumDirection id="programming-development" title="Programming & AI-Assisted Development">
            <dl className="grid gap-3 md:grid-cols-3">
              <div><dt className="font-semibold text-ink-primary">Programming Foundations</dt><dd>Python and selected C++ exercises, with algorithms, data structures, and problem decomposition.</dd></div>
              <div><dt className="font-semibold text-ink-primary">Software Development</dt><dd>Design small interactive applications, implement requirements, and test and debug through project work.</dd></div>
              <div><dt className="font-semibold text-ink-primary">AI-Assisted Development</dt><dd>Use coding assistants and agents such as Codex with human code review, iterative testing, and responsible handling of inputs.</dd></div>
            </dl>
            <div>
              <h5 className="mb-2 font-serif text-base font-medium text-ink-primary">Sample Workshop</h5>
              <SampleWorkshop workshop={programmingWorkshop} />
            </div>
          </CurriculumDirection>

          <CurriculumDirection id="ap-ib-education" title="AP & IB STEM Education">
            <p>{k12StemOutreach.apIbIntro}</p>
            <div className="grid gap-3 md:grid-cols-3">
              {subjects.map(({ subject, advancedPlacement, ibDiploma }) => (
                <article key={subject} className="border-t border-academic-border py-3 print-atomic">
                  <h5 className="font-serif text-base font-medium text-ink-primary">{subject}</h5>
                  <dl className="mt-2 space-y-2">
                    <div><dt className="text-xs font-semibold text-academic-navy">Advanced Placement (AP)</dt>
                      <dd><ul>{advancedPlacement.map((course) => <li key={course}>{course}</li>)}</ul></dd>
                    </div>
                    <div><dt className="text-xs font-semibold text-academic-navy">IB Diploma Programme</dt>
                      <dd><ul>{ibDiploma.map((course) => <li key={course}>{course}</li>)}</ul></dd>
                    </div>
                  </dl>
                </article>
              ))}
            </div>
            <div className="border-l-2 border-academic-border pl-3">
              <h5 className="font-serif text-base font-medium text-ink-primary">AP Career Kickstart Course Status</h5>
              <dl className="mt-1 space-y-2">
                {careerKickstartCourses.map(({ title, status, url }) => (
                  <div key={title}>
                    <dt><a href={url} className={textLink}>{title}</a></dt>
                    <dd>{status}</dd>
                  </div>
                ))}
              </dl>
              <p className="mt-2 text-xs">Status checked December 3, 2026.</p>
            </div>
            <p>{k12StemOutreach.relatedIbNote}</p>
            <div className="flex flex-wrap gap-x-5 gap-y-2">
              <a href="https://apcentral.collegeboard.org/courses" className={textLink}>College Board course list</a>
              <a href="https://www.ibo.org/programmes/diploma-programme/curriculum/" className={textLink}>IB Diploma Programme curriculum</a>
            </div>
          </CurriculumDirection>

          <CurriculumDirection id="mathematics-enrichment" title="Mathematics Enrichment & Competitions">
            <dl className="grid gap-3 sm:grid-cols-2">
              <div><dt className="font-semibold text-ink-primary">Mathematical Foundations</dt><dd>Algebra, geometry, functions, number theory, combinatorics, and probability.</dd></div>
              <div><dt className="font-semibold text-ink-primary">Advanced Problem-Solving</dt><dd>Reason through non-routine problems, build models, explain solutions, and compare strategies.</dd></div>
              <div><dt className="font-semibold text-ink-primary">Interactive Mathematics</dt><dd>Use visualization, exploratory tasks, and game-based examples to test mathematical ideas.</dd></div>
            </dl>
            <div>
              <h5 className="font-serif text-base font-medium text-ink-primary">Competition Preparation</h5>
              <dl className="mt-2 grid gap-3 sm:grid-cols-2">
                {k12StemOutreach.mathContests.map(({ name, description }) => (
                  <div key={name}><dt className="font-semibold text-ink-primary">{name}</dt><dd>{description}</dd></div>
                ))}
              </dl>
              <p className="mt-2">Potential Canadian practice materials include the University of Waterloo’s <a href="https://cemc.uwaterloo.ca/contests" className={textLink}>Gauss and Pascal, Cayley, and Fermat contests</a>.</p>
            </div>
            <ProjectNote project={escapeFromMars} />
          </CurriculumDirection>
        </div>

        <section id="responsible-ai" tabIndex={-1} aria-labelledby="responsible-ai-heading"
          className="mt-6 scroll-mt-20 border-t border-academic-border pt-4 print:mt-3">
          <h4 id="responsible-ai-heading" className="font-serif text-lg font-medium text-ink-primary">
            Responsible AI in Education
          </h4>
          <p className="mt-1.5 text-sm text-ink-muted">These principles guide curriculum, workshop, and educational software design.</p>
          <dl className="mt-3 grid gap-x-6 gap-y-3 text-sm sm:grid-cols-2 print:gap-y-1">
            <div>
              <dt className="font-semibold text-ink-primary">Human Oversight</dt>
              <dd className="text-ink-muted">Educators and learners retain judgement and responsibility for decisions and feedback.</dd>
            </div>
            <div>
              <dt className="font-semibold text-ink-primary">Privacy &amp; Data Protection</dt>
              <dd className="text-ink-muted">Use only the learner data needed for the activity. Keep identifying information out of AI prompts.</dd>
            </div>
            <div>
              <dt className="font-semibold text-ink-primary">Academic Integrity</dt>
              <dd className="text-ink-muted">Encourage independent reasoning, appropriate attribution, and disclosure of AI assistance when required.</dd>
            </div>
            <div>
              <dt className="font-semibold text-ink-primary">Accuracy &amp; Transparency</dt>
              <dd className="text-ink-muted">Check outputs against reliable sources or tests and explain uncertainty, limitations, and errors.</dd>
            </div>
            <div>
              <dt className="font-semibold text-ink-primary">Inclusive Learning</dt>
              <dd className="text-ink-muted">Plan for different learning needs, accessible materials, and alternatives when AI tools create barriers.</dd>
            </div>
            <div>
              <dt className="font-semibold text-ink-primary">AI Literacy &amp; Critical Thinking</dt>
              <dd className="text-ink-muted">Teach learners to question how models work, where they fail, and how bias can affect results.</dd>
            </div>
          </dl>
        </section>
      </div>

      <div className="mt-9 print:mt-4">
        <h3 className="print-keep-with-next font-serif text-xl font-medium text-ink-primary">Educational Collaboration</h3>
        <p className="mt-2 max-w-[72ch] text-sm leading-relaxed text-ink-muted">I am interested in working with schools, education and research institutions, and technology organizations to develop rigorous AI and STEM learning experiences.</p>
        <dl className="mt-4 grid gap-x-6 gap-y-4 text-sm sm:grid-cols-2 print:gap-y-2">
          {collaborationAreas.map(({ title, description }) => (
            <div key={title} className="border-t border-academic-border pt-2">
              <dt className="font-semibold text-ink-primary">{title}</dt>
              <dd className="mt-1 text-ink-muted">{description}</dd>
            </div>
          ))}
        </dl>
        <a href="#cv-contact" className="mt-5 inline-block border border-academic-navy px-4 py-2 text-sm font-medium text-academic-navy hover:bg-surface-secondary">
          Discuss Educational Collaboration
        </a>
      </div>
    </>
  );
}
