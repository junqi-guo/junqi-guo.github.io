import { graduateCourses, undergraduateCourses } from "@/data/teaching";

const courses = [...undergraduateCourses, ...graduateCourses];
const disciplines = [
  {
    title: "Computer Science",
    courseIds: ["ug-intro-ai", "ug-python-internship"],
    teaching: "AI and intelligent systems, computational thinking, algorithms, data structures, and Python.",
    expertise: "Machine learning, computer vision, natural language processing, and programming in Python and C++.",
    application: "Introductory AI and programming activities that connect models and algorithms with observable results.",
  },
  {
    title: "Electrical Engineering",
    courseIds: ["ug-modern-comm", "ug-dsp-dip", "grad-digital-comm"],
    teaching: "Signals and systems, digital signal and image processing, modulation, and communication systems.",
    expertise: "Academic training in communication engineering and research in wireless communications, sensing, and signal processing.",
    application: "Learning activities that use measurement and modelling to explain signals, sensors, and communications.",
  },
];

const interdisciplinaryFoundations = [
  { title: "Mathematics", description: "Probability, stochastic processes, Fourier analysis, and mathematical modelling." },
  { title: "Physics", description: "Engineering applications of signal transmission, wireless communication, and sensing." },
  { title: "Computing", description: "Programming, algorithms, information processing, and artificial intelligence." },
  { title: "Engineering", description: "Applied system design, data acquisition, experimentation, and iterative problem-solving." },
];

export function TeachingExpertise() {
  return (
    <div className="mt-10 print:mt-4">
      <h3 id="teaching-expertise" tabIndex={-1} className="print-keep-with-next scroll-mt-20 font-serif text-xl font-medium text-ink-primary">
        Teaching Expertise in Computer Science &amp; Electrical Engineering
      </h3>
      <div className="mt-4 grid gap-4 md:grid-cols-2 print:mt-2 print:gap-2">
        {disciplines.map(({ title, courseIds, teaching, expertise, application }) => (
          <article key={title} className="border-t-2 border-scholarly-blue pt-3 print:p-2">
            <h4 className="font-serif text-lg font-medium text-academic-navy">{title}</h4>
            <dl className="mt-3 space-y-3 text-sm leading-relaxed print:mt-1 print:space-y-1">
              <div>
                <dt className="font-semibold text-ink-primary">University Courses Taught</dt>
                <dd className="text-ink-muted">
                  <p>{teaching}</p>
                  <ul className="mt-1 list-disc pl-4">
                    {courses.filter(({ id }) => courseIds.includes(id)).map(({ id, title }) => (
                      <li key={id}><a href={`#${id}`} className="underline">{title}</a></li>
                    ))}
                  </ul>
                </dd>
              </div>
              <div>
                <dt className="font-semibold text-ink-primary">Research &amp; Technical Expertise</dt>
                <dd className="text-ink-muted">{expertise}</dd>
              </div>
              <div>
                <dt className="font-semibold text-ink-primary">Potential Educational Applications</dt>
                <dd className="text-ink-muted">{application}</dd>
              </div>
            </dl>
          </article>
        ))}
      </div>
      <div className="mt-5 border-l-2 border-academic-navy bg-surface-secondary px-4 py-3 print:mt-2 print:py-1">
        <h4 className="font-serif text-lg font-medium text-ink-primary">Interdisciplinary STEM Foundations</h4>
        <p className="mt-1 text-sm text-ink-muted">Connections drawn from university coursework, engineering training, and research.</p>
        <dl className="mt-2 grid gap-x-6 gap-y-3 text-sm sm:grid-cols-2 print:gap-y-1">
          {interdisciplinaryFoundations.map(({ title, description }) => (
            <div key={title} className="print-atomic">
              <dt className="font-semibold text-ink-primary">{title}</dt>
              <dd className="text-ink-muted">{description}</dd>
            </div>
          ))}
        </dl>
      </div>
      <a href="#stem-education" className="mt-4 inline-block text-sm font-medium underline">
        Explore AI &amp; STEM Education
      </a>
    </div>
  );
}
