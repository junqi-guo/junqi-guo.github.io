import { profile } from "@/data/profile";

const secondaryAction =
  "inline-flex min-h-10 items-center justify-center border border-control bg-white px-2 py-2 text-center text-[13px] font-medium text-academic-navy hover:border-academic-navy hover:underline sm:px-3 sm:text-sm";

export function HeroHeader() {
  return (
    <header
      id="top"
      className="-mt-4 scroll-mt-20 border-t-[3px] border-academic-navy pt-4 sm:mt-0 sm:pt-6 print:mt-0 print:border-0 print:bg-transparent print:p-0"
    >
      <div className="grid grid-cols-[minmax(0,1fr)_4rem] items-start gap-x-3 gap-y-2.5 min-[375px]:grid-cols-[minmax(0,1fr)_5rem] sm:grid-cols-[minmax(0,1fr)_11rem] sm:gap-x-8 sm:gap-y-3.5 print:grid-cols-[minmax(0,1fr)_5rem] print:gap-y-1">
        <p className="col-span-2 font-sans text-[11px] font-semibold uppercase tracking-[0.14em] text-academic-navy sm:col-span-1 print:text-[7.5pt]">
          {profile.portfolioTitle}
        </p>

        <div className="col-start-1 row-start-2 self-center sm:self-start">
          <h1 className="font-serif text-[1.65rem] font-normal leading-[1.04] tracking-tight text-ink-primary min-[375px]:text-[1.9rem] sm:text-4xl lg:text-[3.3rem] print:text-[20pt]">
            {profile.displayName}
          </h1>
          <p className="mt-2.5 text-sm font-semibold leading-snug text-academic-navy sm:text-base print:mt-1 print:text-[9.5pt]">
            {profile.subtitle}
          </p>
        </div>

        <div className="relative col-start-2 row-start-2 aspect-[4/5] overflow-hidden border border-academic-border bg-white sm:row-span-4 sm:row-start-1 print:row-span-3 print:row-start-1">
          <picture>
            <source media="(max-width: 639px)" srcSet="/avatar-small.webp" type="image/webp" />
            <img
              src={profile.avatarPath}
              alt={`Portrait of ${profile.displayName}`}
              width={533}
              height={800}
              fetchPriority="high"
              className="absolute inset-0 h-full w-full object-cover object-top"
            />
          </picture>
        </div>

        <div className="col-span-2 row-start-3 max-w-[58ch] space-y-2 sm:col-span-1 sm:space-y-2.5 print:space-y-1">
          <p className="text-sm font-medium leading-snug text-ink-primary print:text-[9pt]">
            {profile.formerRole}
          </p>
          <p className="text-xs text-ink-muted print:text-[8.25pt]">{profile.location}</p>
          <p className="text-[15px] leading-relaxed text-ink-muted sm:text-base print:text-[8.75pt]">
            {profile.introduction}
          </p>
        </div>

        <div className="col-span-2 row-start-4 mt-1 grid grid-cols-[minmax(0,1.6fr)_minmax(0,1fr)] gap-2 min-[375px]:flex min-[375px]:flex-wrap sm:col-span-1 print:hidden">
          <a
            href={profile.cvPath}
            target="_blank"
            rel="noopener noreferrer"
            className="col-span-2 inline-flex min-h-10 items-center justify-self-start border border-academic-navy bg-academic-navy px-3 py-2 text-sm font-medium text-white hover:underline"
          >
            Academic CV (PDF)
          </a>
          <a href="#research" className={secondaryAction}>Explore My Research</a>
          <a href="#cv-contact" className={secondaryAction}>Contact Me</a>
        </div>
      </div>
    </header>
  );
}
