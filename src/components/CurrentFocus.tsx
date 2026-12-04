import { currentFocusAreas } from "@/data/currentFocus";

const focusIcons = {
  research: "M8 3v7l-4.5 7.5A2 2 0 0 0 5.2 21h13.6a2 2 0 0 0 1.7-3.5L16 10V3M6 3h12M6 14h12",
  leadership: "M12 3 2 8l10 5 10-5-10-5ZM5 11v5c2 2 4 3 7 3s5-1 7-3v-5M22 8v7",
  education: "M12 6v14m0-14C9 4 5 4 2 5v14c3-1 7-1 10 1m0-14c3-2 7-2 10-1v14c-3-1-7-1-10 1",
  software: "m8 6-6 6 6 6m8-12 6 6-6 6m-2-15-4 18",
};

export function CurrentFocus() {
  return (
    <section
      id="current-focus"
      aria-labelledby="current-focus-heading"
      tabIndex={-1}
      className="mb-9 scroll-mt-20 border-b border-academic-border pb-8 print:hidden"
    >
      <h3 id="current-focus-heading" className="font-serif text-2xl font-medium text-ink-primary">
        Current Focus
      </h3>
      <p className="mt-2 max-w-[64ch] text-sm leading-relaxed text-ink-muted">
        I build on my academic career to advance educational AI research, academic leadership, STEM education, and technology development.
      </p>

      <div className="mt-5 grid gap-x-7 gap-y-6 sm:grid-cols-2">
        {currentFocusAreas.map(({ id, title, description, topics, foundation, evidence, projects, links }) => (
          <article
            key={id}
            aria-labelledby={`focus-${id}-heading`}
            className="flex min-w-0 flex-col border-t border-academic-border pt-4"
          >
            <div className="flex items-start gap-3">
              <div className="shrink-0 pt-0.5 text-scholarly-blue">
                <svg
                  aria-hidden="true"
                  className="h-5 w-5"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.5"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                >
                  <path d={focusIcons[id]} />
                </svg>
              </div>
              <h4 id={`focus-${id}-heading`} className="self-center font-serif text-lg font-medium leading-snug text-ink-primary">
                {title}
              </h4>
            </div>
            <p className="mt-3 text-sm leading-relaxed text-ink-muted">{description}</p>

            <ul aria-label="Focus topics" className="mt-3 flex flex-wrap gap-1.5">
              {topics.map((topic) => (
                <li key={topic} className="bg-surface-secondary px-2 py-1 text-xs leading-snug text-ink-primary">
                  {topic}
                </li>
              ))}
            </ul>

            <div className="mt-4 border-t border-academic-border pt-3">
              <h5 className="font-sans text-xs font-semibold text-academic-navy">{foundation}</h5>
              {evidence && (
                <ul className="mt-2 list-disc space-y-1.5 pl-4 text-sm leading-relaxed text-ink-muted marker:text-academic-navy">
                  {evidence.map(({ text, href }) => (
                    <li key={text}>
                      {href ? <a href={href} className="underline">{text}</a> : text}
                    </li>
                  ))}
                </ul>
              )}
              {projects && (
                <ul className="mt-2 space-y-3 text-sm leading-relaxed text-ink-muted">
                  {projects.map(({ id, name, type, status, description, creatorCredit }) => (
                    <li key={id}>
                      <p className="flex flex-wrap items-baseline gap-x-2">
                        <strong className="font-semibold text-ink-primary">{name}</strong>
                        {status && <span className="text-xs font-medium text-academic-navy">{status}</span>}
                      </p>
                      <p className="text-xs font-medium text-ink-muted">{type}</p>
                      {creatorCredit && <p className="text-xs text-ink-muted">{creatorCredit}</p>}
                      <p className="mt-1">{description}</p>
                    </li>
                  ))}
                </ul>
              )}
            </div>

            {links && (
              <div className="mt-auto flex flex-wrap gap-x-4 gap-y-2 pt-4 text-sm font-medium">
                {links.map(({ label, href }) => (
                  <a key={href} href={href} className="underline decoration-academic-border underline-offset-4 hover:decoration-academic-navy">
                    {label}
                  </a>
                ))}
              </div>
            )}
          </article>
        ))}
      </div>
    </section>
  );
}
