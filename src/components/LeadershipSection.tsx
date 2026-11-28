import { leadershipRoles } from "@/data/leadership";

export function LeadershipSection() {
  return (
    <section
      id="leadership"
      className="scroll-mt-20 border-b border-academic-border py-14"
    >
      <div className="print-keep-with-next mb-6 flex items-baseline justify-between gap-4 border-b border-academic-border pb-3 print:mb-2.5 print:pb-1">
        <h2 className="font-serif text-2xl font-medium text-ink-primary sm:text-[1.75rem]">
          Academic Leadership &amp; Governance
        </h2>
        <span className="font-mono text-xs text-ink-muted">02</span>
      </div>

      <div className="space-y-10 print:space-y-4">
        {leadershipRoles.map((entry) => {
          const leadResponsibilities = entry.responsibilities?.slice(0, 2) ?? [];
          const restResponsibilities = entry.responsibilities?.slice(2) ?? [];

          return (
            <article
              key={entry.id}
              className="print-flow space-y-4 print:space-y-2"
            >
              {entry.pillars ? (
                <div className="space-y-5 print:space-y-2">
                  {entry.pillars.map((pillar, pillarIdx) => {
                    const leadItems = pillar.items.slice(0, 2);
                    const restItems = pillar.items.slice(2);
                    const isFirstPillar = pillarIdx === 0;

                    return (
                      <div key={pillar.id} className="print-flow">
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
                                className={`border-l-2 border-academic-navy/80 bg-surface-secondary/70 pt-4 pr-5 pl-5 print:bg-transparent print:pt-1.5 print:pr-1 print:pl-3 ${
                                  restItems.length === 0
                                    ? "pb-4 print:pb-1.5"
                                    : "pb-0"
                                }`}
                              >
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
                            </div>

                            {restItems.length > 0 && (
                              <div className="border-l-2 border-academic-navy/80 bg-surface-secondary/70 pt-2.5 pr-5 pb-4 pl-5 print:bg-transparent print:pt-1 print:pr-1 print:pb-1.5 print:pl-3">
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
                          <div className="print-flow border-l-2 border-academic-navy/80 bg-surface-secondary/70 py-4 pr-5 pl-5 print:bg-transparent print:py-1.5 print:pr-1 print:pl-3">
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
    </section>
  );
}
