"use client";

import { useEffect, useState } from "react";
import { profile } from "@/data/profile";

export interface NavSectionItem {
  id: string;
  label: string;
  shortLabel: string;
}

export const NAV_SECTIONS: NavSectionItem[] = [
  { id: "overview", label: "Overview & Profile", shortLabel: "Overview" },
  {
    id: "leadership",
    label: "Academic Leadership",
    shortLabel: "Leadership",
  },
  { id: "research", label: "Research & Impact", shortLabel: "Research" },
  {
    id: "teaching",
    label: "Teaching & Mentorship",
    shortLabel: "Teaching",
  },
  { id: "service", label: "Academic Service", shortLabel: "Service" },
  { id: "publications", label: "Publications", shortLabel: "Publications" },
];

export function MobileSectionBar() {
  const [activeId, setActiveId] = useState<string>("overview");

  useEffect(() => {
    const elements = NAV_SECTIONS.map((s) =>
      document.getElementById(s.id)
    ).filter((el): el is HTMLElement => el !== null);

    if (elements.length === 0) return;

    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries
          .filter((entry) => entry.isIntersecting)
          .sort(
            (a, b) => a.boundingClientRect.top - b.boundingClientRect.top
          );
        if (visible.length > 0) {
          setActiveId(visible[0].target.id);
        }
      },
      { rootMargin: "-15% 0px -70% 0px", threshold: 0 }
    );

    elements.forEach((el) => observer.observe(el));
    return () => observer.disconnect();
  }, []);

  return (
    <nav
      aria-label="Section navigation"
      className="no-print sticky top-0 z-30 border-b border-academic-border bg-surface-primary lg:hidden print:hidden"
    >
      <div className="mx-auto flex max-w-6xl items-center justify-between gap-3 px-4 py-2.5 sm:px-6">
        <div className="flex items-center gap-1 overflow-x-auto pb-0.5 text-xs">
          {NAV_SECTIONS.map((item) => {
            const isActive = activeId === item.id;
            return (
              <a
                key={item.id}
                href={`#${item.id}`}
                aria-current={isActive ? "location" : undefined}
                className={`shrink-0 rounded-xs px-2.5 py-1.5 font-medium no-underline transition-colors ${
                  isActive
                    ? "bg-academic-navy text-white"
                    : "text-ink-muted hover:bg-surface-secondary hover:text-ink-primary"
                }`}
              >
                {item.shortLabel}
              </a>
            );
          })}
        </div>
        <a
          href={profile.cvPath}
          target="_blank"
          rel="noopener noreferrer"
          className="shrink-0 border border-academic-navy px-2.5 py-1 font-mono text-[11px] font-medium text-academic-navy no-underline hover:bg-academic-navy hover:text-white transition-colors"
        >
          CV (PDF)
        </a>
      </div>
    </nav>
  );
}

export function DesktopSidebarNav() {
  const [activeId, setActiveId] = useState<string>("overview");

  useEffect(() => {
    const elements = NAV_SECTIONS.map((s) =>
      document.getElementById(s.id)
    ).filter((el): el is HTMLElement => el !== null);

    if (elements.length === 0) return;

    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries
          .filter((entry) => entry.isIntersecting)
          .sort(
            (a, b) => a.boundingClientRect.top - b.boundingClientRect.top
          );
        if (visible.length > 0) {
          setActiveId(visible[0].target.id);
        }
      },
      { rootMargin: "-12% 0px -72% 0px", threshold: 0 }
    );

    elements.forEach((el) => observer.observe(el));
    return () => observer.disconnect();
  }, []);

  return (
    <aside className="no-print hidden lg:block print:hidden">
      <div className="sticky top-12 flex flex-col justify-between pr-6">
        <div>
          <a
            href="#top"
            className="block font-serif text-lg font-medium text-ink-primary no-underline"
          >
            {profile.displayName}
          </a>
          <p className="mt-1 text-xs leading-relaxed text-ink-muted">
            Professor of Artificial Intelligence
            <br />
            Ontario, Canada
          </p>

          <div className="my-6 h-px bg-academic-border" />

          <nav aria-label="On this page">
            <p className="mb-3 font-mono text-[11px] uppercase tracking-wider text-ink-muted">
              Contents
            </p>
            <ul className="space-y-1 border-l border-academic-border">
              {NAV_SECTIONS.map((item) => {
                const isActive = activeId === item.id;
                return (
                  <li key={item.id}>
                    <a
                      href={`#${item.id}`}
                      aria-current={isActive ? "location" : undefined}
                      className={`-ml-px block border-l-2 py-1.5 pl-3.5 text-sm no-underline transition-colors ${
                        isActive
                          ? "border-academic-navy font-medium text-academic-navy"
                          : "border-transparent text-ink-muted hover:border-ink-muted/40 hover:text-ink-primary"
                      }`}
                    >
                      {item.label}
                    </a>
                  </li>
                );
              })}
            </ul>
          </nav>

          <div className="my-6 h-px bg-academic-border" />

          <div className="space-y-2.5 text-xs text-ink-muted">
            <p className="font-mono text-[11px] uppercase tracking-wider text-ink-muted">
              Direct Contact
            </p>
            <a
              href={`mailto:${profile.email}`}
              className="block break-all text-ink-primary hover:text-academic-navy hover:underline"
            >
              {profile.email}
            </a>
            <div className="pt-2">
              <a
                href={profile.cvPath}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex w-full items-center justify-center gap-2 border border-academic-navy bg-surface-primary px-3 py-2 text-xs font-medium text-academic-navy no-underline transition-colors hover:bg-academic-navy hover:text-white"
              >
                <svg
                  className="h-3.5 w-3.5"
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
                Download CV (PDF)
              </a>
            </div>
          </div>
        </div>
      </div>
    </aside>
  );
}
