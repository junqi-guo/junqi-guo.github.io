import { leadershipRoles, undergraduateProgramEstablishments, viceDeanAppointment } from "@/data/leadership";

export function LeadershipSection() {
  return (
    <>
      <div className="mb-8 border-b border-academic-border pb-4 print:mb-3">
        <h3 className="font-serif text-lg font-medium text-ink-primary">Leadership Overview</h3>
        <p className="mt-2 text-sm text-ink-primary">
          Former {viceDeanAppointment.role}, {viceDeanAppointment.faculty}, {viceDeanAppointment.organization} ({viceDeanAppointment.period}).
        </p>
        <p className="mt-1.5 text-sm text-ink-muted">
          My administrative work included cross-campus program establishment, curriculum design, teaching evaluation, university partnerships, and admissions outreach.
        </p>
        <div className="no-print mt-3 flex flex-wrap gap-x-4 gap-y-1 text-sm font-medium">
          <a href={`#${undergraduateProgramEstablishments.detailId}`} className="underline">Program establishment and evaluation</a>
          <a href="#curriculum-development" className="underline">Curriculum revision</a>
          <a href="#admissions-outreach-leader" className="underline">Admissions in Henan and Anhui</a>
        </div>
      </div>
      <div className="space-y-10 print:space-y-4">
        {leadershipRoles.map((entry) => {
          const leadResponsibilities = entry.responsibilities?.slice(0, 2) ?? [];
          const restResponsibilities = entry.responsibilities?.slice(2) ?? [];

          return (
            <article
              key={entry.id}
              id={entry.id}
              tabIndex={-1}
              className="print-flow scroll-mt-20 space-y-4 print:space-y-2"
            >
              {entry.pillars ? (
                <div className="space-y-5 print:space-y-2">
                  {entry.pillars.map((pillar, pillarIdx) => {
                    const leadItems = pillar.items.slice(0, 2);
                    const restItems = pillar.items.slice(2);
                    const isFirstPillar = pillarIdx === 0;

                    return (
                      <div key={pillar.id} id={pillar.anchor} tabIndex={pillar.anchor ? -1 : undefined} className="print-flow scroll-mt-20">
                        {/* For the first pillar, bind the Role header + Pillar header + first 2 bullets
                            so neither the role nor the pillar ever leaves a stub at a page bottom */}
                        {isFirstPillar ? (
                          <div className="print-flow">
                            <div className="print-lead-group">
                              <div className="print-keep-with-next mb-5 flex flex-col justify-between gap-1 sm:flex-row sm:items-baseline print:mb-2 print:flex-row print:items-baseline">
                                <div>
                                  <h3 className="font-serif text-xl font-medium text-ink-primary">
                                    {entry.role}
                                  </h3>
                                  <p className="text-sm text-ink-muted print:text-[8.25pt]">
                                    {entry.unit
                                      ? `${entry.unit}, ${entry.organization}`
                                      : entry.organization}
                                  </p>
                                </div>
                                <span className="shrink-0 font-mono text-xs font-medium text-academic-navy print:text-[8.25pt]">
                                  {entry.period}
                                </span>
                              </div>

                              <div
                                className={`border-l-2 border-muted-gold bg-surface-secondary pt-4 pr-5 pl-5 print:bg-transparent print:pt-1.5 print:pr-1 print:pl-3 ${
                                  restItems.length === 0
                                    ? "pb-4 print:pb-1.5"
                                    : "pb-0"
                                }`}
                              >
                                <h4 className="print-keep-with-next font-mono text-xs font-semibold uppercase tracking-wider text-academic-navy print:text-[8pt]">
                                  {pillar.title}
                                </h4>
                                {pillar.anchor === undergraduateProgramEstablishments.detailId && (
                                  <div className="mt-3 border-b border-academic-border pb-3 print:mt-1.5 print:pb-1.5">
                                    <p className="text-sm font-medium text-ink-primary">
                                      {undergraduateProgramEstablishments.count} campus-specific program establishments. {undergraduateProgramEstablishments.scope}
                                    </p>
                                    <dl className="mt-3 grid gap-x-6 gap-y-3 border-y border-academic-border py-3 text-sm sm:grid-cols-2 print:mt-1">
                                      {undergraduateProgramEstablishments.campuses.map(({ campus, programs }) => (
                                        <div key={campus}>
                                          <dt className="font-medium text-academic-navy">{campus}</dt>
                                          {programs.map((program) => <dd key={program}>{program}</dd>)}
                                        </div>
                                      ))}
                                    </dl>
                                  </div>
                                )}
                                <ul className="mt-3 space-y-2.5 text-sm leading-relaxed text-ink-primary/90 print:mt-1 print:space-y-1 print:text-[8.75pt] print:leading-[1.36]">
                                  {leadItems.map((item, idx) => (
                                    <li
                                      key={idx}
                                      className="flex gap-2.5 print:gap-2"
                                    >
                                      <span
                                        className="mt-2 h-1.5 w-1.5 shrink-0 bg-academic-navy/60 print:mt-1.5 print:h-1 print:w-1"
                                        aria-hidden="true"
                                      />
                                      <span>{item}</span>
                                    </li>
                                  ))}
                                </ul>
                              </div>
                            </div>

                            {restItems.length > 0 && (
                              <div className="border-l-2 border-muted-gold bg-surface-secondary pt-2.5 pr-5 pb-4 pl-5 print:bg-transparent print:pt-1 print:pr-1 print:pb-1.5 print:pl-3">
                                <ul className="space-y-2.5 text-sm leading-relaxed text-ink-primary/90 print:space-y-1 print:text-[8.75pt] print:leading-[1.36]">
                                  {restItems.map((item, idx) => (
                                    <li
                                      key={idx}
                                      className="flex gap-2.5 print:gap-2"
                                    >
                                      <span
                                        className="mt-2 h-1.5 w-1.5 shrink-0 bg-academic-navy/60 print:mt-1.5 print:h-1 print:w-1"
                                        aria-hidden="true"
                                      />
                                      <span>{item}</span>
                                    </li>
                                  ))}
                                </ul>
                              </div>
                            )}
                          </div>
                        ) : (
                          <div className="print-flow border-l-2 border-muted-gold bg-surface-secondary py-4 pr-5 pl-5 print:bg-transparent print:py-1.5 print:pr-1 print:pl-3">
                            {/* Anti-stub lead group: pillar header + first 2 bullets stay together */}
                            <div className="print-lead-group">
                              <h4 className="print-keep-with-next font-mono text-xs font-semibold uppercase tracking-wider text-academic-navy print:text-[8pt]">
                                {pillar.title}
                              </h4>
                              <ul className="mt-3 space-y-2.5 text-sm leading-relaxed text-ink-primary/90 print:mt-1 print:space-y-1 print:text-[8.75pt] print:leading-[1.36]">
                                {leadItems.map((item, idx) => (
                                  <li
                                    key={idx}
                                    className="flex gap-2.5 print:gap-2"
                                  >
                                    <span
                                      className="mt-2 h-1.5 w-1.5 shrink-0 bg-academic-navy/60 print:mt-1.5 print:h-1 print:w-1"
                                      aria-hidden="true"
                                    />
                                    <span>{item}</span>
                                  </li>
                                ))}
                              </ul>
                            </div>

                            {restItems.length > 0 && (
                              <ul className="mt-2.5 space-y-2.5 text-sm leading-relaxed text-ink-primary/90 print:mt-1 print:space-y-1 print:text-[8.75pt] print:leading-[1.36]">
                                {restItems.map((item, idx) => (
                                  <li
                                    key={idx}
                                    className="flex gap-2.5 print:gap-2"
                                  >
                                    <span
                                      className="mt-2 h-1.5 w-1.5 shrink-0 bg-academic-navy/60 print:mt-1.5 print:h-1 print:w-1"
                                      aria-hidden="true"
                                    />
                                    <span>{item}</span>
                                  </li>
                                ))}
                              </ul>
                            )}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              ) : (
                <div>
                  {/* Anti-stub lead group: role header + first 2 bullets stay together */}
                  <div className="print-lead-group">
                    <div className="print-keep-with-next flex flex-col justify-between gap-1 sm:flex-row sm:items-baseline print:flex-row print:items-baseline">
                      <div>
                        <h3 className="font-serif text-xl font-medium text-ink-primary">
                          {entry.role}
                        </h3>
                        <p className="text-sm text-ink-muted print:text-[8.25pt]">
                          {entry.unit
                            ? `${entry.unit}, ${entry.organization}`
                            : entry.organization}
                        </p>
                      </div>
                      <span className="shrink-0 font-mono text-xs font-medium text-academic-navy print:text-[8.25pt]">
                        {entry.period}
                      </span>
                    </div>

                    {leadResponsibilities.length > 0 && (
                      <ul className="mt-4 space-y-2 border-l border-academic-border pl-5 text-sm leading-relaxed text-ink-primary/90 print:mt-1.5 print:space-y-1 print:pl-3 print:text-[8.75pt] print:leading-[1.36]">
                        {leadResponsibilities.map((item, idx) => (
                          <li key={idx} className="flex gap-2.5 print:gap-2">
                            <span
                              className="mt-2 h-1 w-1 shrink-0 bg-ink-muted print:mt-1.5"
                              aria-hidden="true"
                            />
                            <span>{item}</span>
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>

                  {restResponsibilities.length > 0 && (
                    <ul className="space-y-2 border-l border-academic-border pt-2 pl-5 text-sm leading-relaxed text-ink-primary/90 print:space-y-1 print:pt-1 print:pl-3 print:text-[8.75pt] print:leading-[1.36]">
                      {restResponsibilities.map((item, idx) => (
                        <li key={idx} className="flex gap-2.5 print:gap-2">
                          <span
                            className="mt-2 h-1 w-1 shrink-0 bg-ink-muted print:mt-1.5"
                            aria-hidden="true"
                          />
                          <span>{item}</span>
                        </li>
                      ))}
                    </ul>
                  )}
                </div>
              )}
            </article>
          );
        })}
      </div>
    </>
  );
}
