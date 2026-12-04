import {
  appliedImpactCases,
  educationalAiResearchInterests,
  fundedGrants,
  principalInvestigatorGrants as piGrants,
  researchContributions,
} from "@/data/research";
import { bnuTeachingAndResearch, profile } from "@/data/profile";
import { publications } from "@/data/publications";
import { selectedPublications } from "@/data/selectedPublications";

const professor = profile.appointments.find(({ id }) => id === "bnu-prof");

export function ResearchSection() {
  const participantGrants = fundedGrants.filter(
    (g) => g.role === "Core Participant"
  );

  return (
    <>
      <div id="research-overview" tabIndex={-1} className="scroll-mt-20">
        <h3 className="font-serif text-lg font-medium text-ink-primary">Research Overview</h3>
        <p className="mt-2 text-sm leading-relaxed text-ink-primary">
          {professor && <>I served as {professor.title} in the {professor.department} at {professor.institution} ({professor.period}). </>}
          My university teaching and research there spanned {bnuTeachingAndResearch.years} years ({bnuTeachingAndResearch.period}).
        </p>
        <p className="mt-2 text-sm text-ink-muted">
          My record includes <a href="#publications" className="underline">{publications.length} academic publications</a> and <a href="#research-grants" className="underline">{fundedGrants.length} funded projects</a>. I served as principal investigator on {piGrants.length} projects.
        </p>
      </div>

      <div className="mt-6 grid gap-6 border-y border-academic-border py-4 sm:grid-cols-2 print:mt-3">
        <div>
          <h3 className="font-serif text-base font-medium text-ink-primary">Established Research Expertise</h3>
          <p className="mt-1.5 text-sm text-ink-muted">
            My published and funded work spans educational AI and information processing, classroom assessment, wearable sensing and physiological signals, and image processing and retrieval.
          </p>
        </div>
        <div>
          <h3 className="font-serif text-base font-medium text-ink-primary">Current Research Interests</h3>
          <ul className="mt-1.5 list-disc space-y-0.5 pl-5 text-sm text-ink-muted">
            {educationalAiResearchInterests.map((interest) => <li key={interest}>{interest}</li>)}
          </ul>
        </div>
      </div>

      {/* Structured Funded Grants: PI vs. Core Participant */}
      <div className="mt-12 print:mt-5">
        <div className="print-keep-with-next flex flex-wrap items-baseline justify-between gap-2">
          <h3 id="research-grants" tabIndex={-1} className="scroll-mt-20 font-serif text-lg font-medium text-ink-primary">
            Research Grants &amp; Funded Projects
          </h3>
          <span className="font-mono text-xs text-ink-muted print:text-[8pt]">
            {piGrants.length} as principal investigator · {participantGrants.length}{" "}
            as key research team member
          </span>
        </div>

        {/* PI Grants */}
        <div className="mt-5 print:mt-2.5">
          <h4 className="mb-2.5 font-mono text-xs font-semibold uppercase tracking-wider text-academic-navy print:mb-1.5 print:text-[8pt]">
            As Principal Investigator ({piGrants.length})
          </h4>
          <div tabIndex={0} role="region" aria-label="Principal investigator projects" className="overflow-x-auto border border-academic-border">
            <table className="w-full border-collapse text-left text-sm">
              <thead>
                <tr className="border-b border-academic-border bg-surface-secondary font-mono text-[11px] uppercase tracking-wider text-ink-muted">
                  <th className="px-4 py-2.5 font-medium">Period</th>
                  <th className="px-4 py-2.5 font-medium">
                    Project &amp; Funding Source
                  </th>
                  <th className="px-4 py-2.5 text-right font-medium">
                    Project Funding
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-academic-border bg-surface-primary">
                {piGrants.map((grant) => (
                  <tr key={grant.id} className="align-top">
                    <td className="whitespace-nowrap px-4 py-3 font-mono text-xs text-academic-navy">
                      {grant.period}
                    </td>
                    <td className="px-4 py-3">
                      <p className="font-medium text-ink-primary">
                        {grant.project}
                      </p>
                      <p className="mt-0.5 text-xs text-ink-muted">
                        {grant.source}
                      </p>
                    </td>
                    <td className="whitespace-nowrap px-4 py-3 text-right font-mono text-xs text-ink-primary">
                      {grant.funding}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Core Participant Grants */}
        <div className="mt-7 print:mt-3.5">
          <h4 className="mb-2.5 font-mono text-xs font-semibold uppercase tracking-wider text-ink-muted print:mb-1.5 print:text-[8pt]">
            As Key Research Team Member ({participantGrants.length})
          </h4>
          <div tabIndex={0} role="region" aria-label="Key research team member projects" className="overflow-x-auto border border-academic-border">
            <table className="w-full border-collapse text-left text-sm">
              <thead>
                <tr className="border-b border-academic-border bg-surface-secondary font-mono text-[11px] uppercase tracking-wider text-ink-muted">
                  <th className="px-4 py-2.5 font-medium">Period</th>
                  <th className="px-4 py-2.5 font-medium">
                    Project &amp; Funding Source
                  </th>
                  <th className="px-4 py-2.5 text-right font-medium">
                    Project Funding
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-academic-border bg-surface-primary">
                {participantGrants.map((grant) => (
                  <tr key={grant.id} className="align-top">
                    <td className="whitespace-nowrap px-4 py-3 font-mono text-xs text-ink-muted">
                      {grant.period}
                    </td>
                    <td className="px-4 py-3">
                      <p className="font-medium text-ink-primary">
                        {grant.project}
                      </p>
                      <p className="mt-0.5 text-xs text-ink-muted">
                        {grant.source}
                      </p>
                    </td>
                    <td className="whitespace-nowrap px-4 py-3 text-right font-mono text-xs text-ink-primary">
                      {grant.funding}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* 4 Core Research Contributions */}
      <div className="mt-12 print:mt-5">
        <h3 className="font-serif text-lg font-medium text-ink-primary">
          Selected Research Contributions
        </h3>
        <div className="mt-4 grid grid-cols-1 gap-5 md:grid-cols-2 print:mt-2 print:block print:space-y-2.5">
          {researchContributions.map((item) => (
            <article
              key={item.id}
              id={item.id}
              className="print-atomic flex flex-col justify-between border-t border-academic-border py-4 print:p-3"
            >
              <div>
                <h4 className="font-serif text-base font-medium leading-snug text-ink-primary">
                  {item.title}
                </h4>
                <p className="mt-2.5 text-sm leading-relaxed text-ink-muted print:mt-1 print:text-[8.75pt] print:leading-[1.38]">
                  {item.summary}
                </p>
              </div>
              <div className="mt-4 flex flex-wrap gap-1.5 border-t border-academic-border/70 pt-3 print:mt-2 print:pt-1.5">
                {item.keywords.map((kw) => (
                  <span
                    key={kw}
                    className="bg-surface-secondary px-2 py-0.5 font-mono text-[11px] text-ink-muted print:border print:border-academic-border print:bg-transparent print:text-[7.5pt]"
                  >
                    {kw}
                  </span>
                ))}
              </div>
            </article>
          ))}
        </div>
      </div>

      {/* 2 National/Provincial Applied Research & Technology Transfer Highlights */}
      <div className="mt-12 print:mt-5">
        <h3 className="font-serif text-lg font-medium text-ink-primary">
          Applied Research &amp; Technology Transfer
        </h3>
        <div className="mt-4 space-y-6 print:mt-2 print:space-y-2.5">
          {appliedImpactCases.map((impact) => {
            const leadHighlights = impact.highlights.slice(0, 2);
            const restHighlights = impact.highlights.slice(2);
            return (
              <article
                key={impact.id}
                id={impact.id}
                tabIndex={-1}
                className="print-flow scroll-mt-20 border-l-[3px] border-muted-gold bg-surface-secondary p-5 sm:p-6 print:bg-transparent print:p-3"
              >
                <div className="print-lead-group">
                  <div className="print-keep-with-next flex flex-wrap items-center justify-between gap-2">
                    <h4 className="font-serif text-lg font-medium text-ink-primary">
                      {impact.title}
                    </h4>
                    <span className="border border-academic-navy/30 bg-surface-primary px-2.5 py-0.5 font-mono text-[11px] font-medium text-academic-navy print:text-[7.5pt]">
                      {impact.badge}
                    </span>
                  </div>
                  {impact.officialTitle && <p lang="zh-Hans" className="mt-1 text-xs text-ink-muted">{impact.officialTitle}</p>}
                  <ul className="mt-4 space-y-2.5 text-sm leading-relaxed text-ink-primary/90 print:mt-1.5 print:space-y-1 print:text-[8.5pt] print:leading-[1.36]">
                    {leadHighlights.map((bullet, idx) => (
                      <li key={idx} className="flex gap-2.5 print:gap-2">
                        <span
                          className="mt-2 h-1.5 w-1.5 shrink-0 bg-academic-navy print:mt-1.5 print:h-1 print:w-1"
                          aria-hidden="true"
                        />
                        <span>{bullet}</span>
                      </li>
                    ))}
                  </ul>
                </div>

                {restHighlights.length > 0 && (
                  <ul className="mt-2.5 space-y-2.5 text-sm leading-relaxed text-ink-primary/90 print:mt-1 print:space-y-1 print:text-[8.5pt] print:leading-[1.36]">
                    {restHighlights.map((bullet, idx) => (
                      <li key={idx} className="flex gap-2.5 print:gap-2">
                        <span
                          className="mt-2 h-1.5 w-1.5 shrink-0 bg-academic-navy print:mt-1.5 print:h-1 print:w-1"
                          aria-hidden="true"
                        />
                        <span>{bullet}</span>
                      </li>
                    ))}
                  </ul>
                )}
                {impact.announcementUrl && (
                  <p className="mt-3 text-sm print:mt-1 print:text-[8.5pt]">
                    <a href={impact.announcementUrl} className="underline">
                      Read the Beijing Normal University Announcement
                    </a>
                  </p>
                )}
              </article>
            );
          })}
        </div>
      </div>

      <div className="no-print mt-9 border-t border-academic-border pt-4">
        <h3 className="font-serif text-lg font-medium text-ink-primary">Selected Research Publications</h3>
        <ul className="mt-2 space-y-1 text-sm">
          {selectedPublications.filter(({ inResearch }) => inResearch).map(({ publication }) => (
            <li key={publication.id}>
              <a href={`#selected-${publication.id}`} className="underline">{publication.title}</a>
            </li>
          ))}
        </ul>
        <div className="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-sm font-medium">
          <a href="#selected-publications" className="underline">Browse Selected Publications</a>
          <a href="#publications" className="underline">View All Publications</a>
        </div>
      </div>
    </>
  );
}
