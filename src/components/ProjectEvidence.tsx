import type { ApprovedProjectEvidence } from "@/data/projects";

export function ProjectEvidence({ evidence }: { evidence?: ApprovedProjectEvidence }) {
  if (!evidence?.approvedForPublication) return null;

  const sections = [
    ["Learning Experience", evidence.features],
    ["Personal Contributions", evidence.personalContributions],
    ["Contributor Credits", evidence.contributors],
  ] as const;
  const links = [
    ...(evidence.repositoryUrl ? [{ label: "Public Repository", url: evidence.repositoryUrl }] : []),
    ...(evidence.references ?? []),
  ];

  return (
    <>
      {evidence.demoUrl && (
        <a href={evidence.demoUrl} className="mt-3 inline-block max-w-full break-words border border-academic-navy px-3 py-2 text-sm font-semibold print:border-0 print:p-0">
          Launch Live Demo
        </a>
      )}
      {!!evidence.metrics?.length && (
        <dl className="mt-4 grid grid-cols-2 gap-x-4 gap-y-3 border-y border-academic-border py-3 sm:grid-cols-3 print:grid-cols-3">
          {evidence.metrics.map(({ value, label }) => (
            <div key={label} className="print-atomic">
              <dt className="text-xs text-ink-muted">{label}</dt>
              <dd className="font-serif text-xl text-academic-navy print:text-base">{value}</dd>
            </div>
          ))}
        </dl>
      )}
      {sections.map(([title, entries]) => entries?.length ? (
        <div key={title} className="mt-4">
          <h4 className="font-serif text-lg text-academic-navy">{title}</h4>
          <ul className="mt-2 list-disc space-y-1 pl-5 text-sm">
            {entries.map(entry => <li key={entry}>{entry}</li>)}
          </ul>
        </div>
      ) : null)}
      {!!(evidence.architectureSteps?.length || evidence.architecture?.length) && (
        <div className="mt-4">
          <h4 className="print-keep-with-next font-serif text-lg text-academic-navy">Technical Architecture</h4>
          {!!evidence.architectureSteps?.length && (
            <ol className="mt-2 grid list-decimal gap-3 pl-5 text-sm sm:grid-cols-3 sm:gap-6 print:grid-cols-3">
              {evidence.architectureSteps.map(({ title, description }) => (
                <li key={title} className="border-t border-academic-border pt-2">
                  <strong>{title}</strong>
                  <p className="mt-1 text-ink-muted">{description}</p>
                </li>
              ))}
            </ol>
          )}
          {evidence.architecture?.map(note => <p key={note} className="mt-2 text-sm text-ink-muted">{note}</p>)}
        </div>
      )}
      {!!evidence.methodology?.length && (
        <div className="mt-4">
          <h4 className="font-serif text-lg text-academic-navy">Development &amp; Release</h4>
          {evidence.methodology.map(note => <p key={note} className="mt-2 text-sm text-ink-muted">{note}</p>)}
        </div>
      )}
      {!!evidence.screenshots?.length && (
        <div className="mt-4 grid gap-4 md:grid-cols-3 print-atomic print:grid-cols-3">
          {evidence.screenshots.map(({ src, width, height, alt, caption }) => (
            <figure key={src}>
              {/* All images are pre-sized local assets for the static export. */}
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={src} width={width} height={height} alt={alt} loading="lazy"
                className="h-auto w-full border border-academic-border" />
              <figcaption className="mt-1 text-sm text-ink-muted">{caption}</figcaption>
            </figure>
          ))}
        </div>
      )}
      {links.length > 0 && (
        <ul className="mt-4 flex flex-wrap gap-x-5 gap-y-2 text-sm">
          {links.map(({ label, url }) => <li key={url}><a href={url} className="underline">{label}</a></li>)}
        </ul>
      )}
    </>
  );
}
