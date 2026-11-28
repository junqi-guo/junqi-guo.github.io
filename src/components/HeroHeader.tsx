import Image from "next/image";
import { profile } from "@/data/profile";

export function HeroHeader() {
  return (
    <header id="top" className="pb-12 print:pb-3">
      <div className="flex flex-col gap-8 sm:flex-row sm:items-start sm:gap-10 print:flex-row print:items-start print:gap-4">
        {/* Rectangular editorial portrait frame */}
        <div className="w-36 shrink-0 sm:w-44 print:w-20">
          <div className="relative aspect-[4/5] w-full overflow-hidden border border-academic-border bg-surface-secondary">
            <Image
              src={profile.avatarPath}
              alt={`Portrait of ${profile.displayName}`}
              fill
              priority
              sizes="(max-width: 640px) 144px, 176px"
              className="object-cover object-top"
            />
          </div>
        </div>

        {/* Scholarly identity & contact block */}
        <div className="min-w-0 flex-1">
          <p className="font-mono text-xs uppercase tracking-widest text-academic-navy print:text-[7.5pt]">
            Faculty Homepage &amp; Curriculum Vitae
          </p>
          <h1 className="mt-2 font-serif text-3xl font-medium tracking-tight text-ink-primary sm:text-4xl lg:text-[2.65rem] lg:leading-[1.12] print:mt-0.5">
            {profile.displayName}
          </h1>
          <p className="mt-2.5 text-base font-medium leading-snug text-ink-primary/90 sm:text-lg print:mt-0.5 print:text-[9.5pt]">
            {profile.subtitle}
          </p>

          <dl className="mt-5 space-y-1.5 text-sm text-ink-muted print:mt-1.5 print:space-y-0.5 print:text-[8.25pt]">
            <div className="flex flex-wrap items-baseline gap-x-2">
              <dt className="font-mono text-xs uppercase tracking-wider text-ink-muted">
                Location:
              </dt>
              <dd className="text-ink-primary">{profile.location}</dd>
            </div>
            <div className="flex flex-wrap items-baseline gap-x-2">
              <dt className="font-mono text-xs uppercase tracking-wider text-ink-muted">
                Email:
              </dt>
              <dd>
                <a
                  href={`mailto:${profile.email}`}
                  className="text-academic-navy hover:underline"
                >
                  {profile.email}
                </a>
              </dd>
            </div>
          </dl>

          <div className="no-print mt-6 flex flex-wrap items-center gap-3 print:hidden">
            <a
              href={profile.cvPath}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-2 border border-academic-navy bg-academic-navy px-4 py-2 text-sm font-medium text-white no-underline transition-colors hover:bg-academic-navy/90"
            >
              <svg
                className="h-4 w-4"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.75"
                aria-hidden="true"
              >
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  d="M12 3v12m0 0l-4-4m4 4l4-4M4 17v2a2 2 0 002 2h12a2 2 0 002-2v-2"
                />
              </svg>
              Download Full CV (PDF)
            </a>
            <a
              href={`mailto:${profile.email}`}
              className="inline-flex items-center gap-2 border border-academic-border bg-surface-primary px-4 py-2 text-sm font-medium text-ink-primary no-underline transition-colors hover:border-academic-navy hover:text-academic-navy"
            >
              Contact via Email
            </a>
          </div>
        </div>
      </div>

      {/* Restrained typographic 4-column institutional metrics strip */}
      <div className="print-atomic mt-10 border-y border-academic-border py-6 print:mt-3 print:py-2">
        <div className="grid grid-cols-1 gap-6 sm:grid-cols-2 xl:grid-cols-4 xl:gap-0 xl:divide-x xl:divide-academic-border print:grid-cols-4 print:gap-3 print:divide-x-0">
          {profile.metrics.map((metric, idx) => (
            <div
              key={metric.id}
              className={
                idx === 0
                  ? "xl:pr-5 print:p-0"
                  : idx === profile.metrics.length - 1
                    ? "xl:pl-5 print:p-0"
                    : "xl:px-5 print:p-0"
              }
            >
              <p className="font-serif text-2xl font-medium tracking-tight text-academic-navy print:text-[12pt]">
                {metric.value}
              </p>
              <p className="mt-1.5 text-xs leading-relaxed text-ink-muted print:mt-0.5 print:text-[7.25pt] print:leading-tight">
                {metric.label}
              </p>
            </div>
          ))}
        </div>
      </div>
    </header>
  );
}
