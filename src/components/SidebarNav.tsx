"use client";

import { useEffect, useRef, useState, type ReactNode } from "react";
import { sections, type SectionId } from "@/data/navigation";
import type { AcademicProfile } from "@/data/profile";

type NavigationProfile = Pick<AcademicProfile, "displayName" | "subtitle" | "location" | "cvPath">;

export function PortfolioNavigation({ children, profile }: { children: ReactNode; profile: NavigationProfile }) {
  const [active, setActive] = useState<SectionId>("overview");
  const [open, setOpen] = useState(false);
  const toggle = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    const targets = sections.map(({ id }) => ({ id, node: document.getElementById(id) }));
    let frame = 0;
    function update() {
      frame = 0;
      const atEnd = window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 2;
      const current = atEnd ? targets[targets.length - 1] : targets.findLast(
        ({ node }) => node && node.getBoundingClientRect().top <= 84
      );
      setActive(current?.id ?? "overview");
    }
    function schedule() {
      if (!frame) frame = requestAnimationFrame(update);
    }
    const observer = new ResizeObserver(schedule);
    observer.observe(document.body);
    window.addEventListener("scroll", schedule, { passive: true });
    window.addEventListener("resize", schedule);
    schedule();
    return () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
      window.removeEventListener("scroll", schedule);
      window.removeEventListener("resize", schedule);
    };
  }, []);

  function links(mobile: boolean) {
    return sections.map(({ id, label }) => (
      <li key={id}>
        <a href={`#${id}`} aria-current={active === id ? "location" : undefined}
          onClick={mobile ? () => {
            setOpen(false);
            document.getElementById(id)?.focus({ preventScroll: true });
          } : undefined}
          className={`block border-l-2 px-3 py-1.5 text-sm hover:bg-surface-secondary ${active === id ? "border-academic-navy bg-surface-secondary font-semibold text-academic-navy" : "border-transparent text-ink-muted"}`}>
          {label}
        </a>
      </li>
    ));
  }

  return (
    <>
      <nav aria-label="On this page" className="sticky top-0 z-30 border-b border-academic-border bg-white lg:hidden print:hidden"
        onBlur={(event) => { if (!event.currentTarget.contains(event.relatedTarget)) setOpen(false); }}
        onKeyDown={(event) => {
          if (event.key === "Escape" && open) { setOpen(false); toggle.current?.focus(); }
        }}>
        <div className="flex items-center justify-between gap-3 px-4 py-2">
          <button ref={toggle} type="button" aria-expanded={open} aria-controls="mobile-sections"
            onClick={() => setOpen(!open)} className="min-h-10 px-1 py-1.5 text-sm font-semibold text-academic-navy">
            {open ? "Close menu" : "Sections"} <span aria-hidden="true" className={`ml-1 inline-block size-2 border-r-2 border-b-2 align-[.15em] ${open ? "rotate-[225deg]" : "rotate-45"}`} />
          </button>
          <a href={profile.cvPath} target="_blank" rel="noopener noreferrer" className="border border-academic-navy inline-flex min-h-9 items-center px-3 py-1 text-sm font-medium">CV (PDF)</a>
        </div>
        <ul id="mobile-sections" hidden={!open} className="absolute inset-x-0 top-full max-h-[calc(100dvh-3.5rem)] overflow-y-auto border-b border-academic-border bg-white px-4 py-2 shadow-sm">
          {links(true)}
        </ul>
      </nav>
      <div className="mx-auto max-w-6xl px-5 py-10 sm:px-8 lg:grid lg:grid-cols-[240px_1fr] lg:gap-12 lg:py-14 print:block print:max-w-none print:p-0">
        <aside className="hidden lg:block print:hidden">
          <div className="sticky top-4 max-h-[calc(100dvh-2rem)] overflow-y-auto border-t-[3px] border-academic-navy pt-4 pr-4 pb-2">
            <a href="#top" className="font-serif text-xl font-medium">{profile.displayName}</a>
            <p className="mt-1 text-xs leading-relaxed text-ink-muted">{profile.subtitle}<br />{profile.location}</p>
            <nav aria-label="On this page" className="my-4 border-y border-academic-border py-3">
              <p className="mb-2 text-xs font-semibold uppercase tracking-wider text-ink-muted">Contents</p>
              <ul>{links(false)}</ul>
            </nav>
            <a href={profile.cvPath} target="_blank" rel="noopener noreferrer" className="inline-block border border-academic-navy px-3 py-2 text-xs font-medium">Open Academic CV (PDF)</a>
          </div>
        </aside>
        {children}
      </div>
    </>
  );
}
