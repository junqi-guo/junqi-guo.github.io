import { ContactSection } from "@/components/ContactSection";
import { HeroHeader } from "@/components/HeroHeader";
import { LeadershipSection } from "@/components/LeadershipSection";
import { OverviewSection } from "@/components/OverviewSection";
import { PrivacyStatement } from "@/components/PrivacyStatement";
import { ProjectsSection } from "@/components/ProjectsSection";
import { PublicationsSection } from "@/components/PublicationsSection";
import { ResearchSection } from "@/components/ResearchSection";
import { SelectedHighlights } from "@/components/SelectedHighlights";
import { ServiceSection } from "@/components/ServiceSection";
import { PortfolioNavigation } from "@/components/SidebarNav";
import { StemEducationSection } from "@/components/StemEducationSection";
import { sections, type SectionId } from "@/data/navigation";
import { Suspense, type ComponentType } from "react";
import { TeachingSection } from "@/components/TeachingSection";
import { profile } from "@/data/profile";

const content: Record<SectionId, ComponentType> = {
  overview: OverviewSection,
  research: ResearchSection,
  teaching: TeachingSection,
  "stem-education": StemEducationSection,
  projects: ProjectsSection,
  leadership: LeadershipSection,
  publications: PublicationsSection,
  service: ServiceSection,
  "cv-contact": ContactSection,
};

export default function HomePage() {
  return (
    <div className="min-h-screen bg-surface-primary text-ink-primary">
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:top-3 focus:left-3 focus:z-50 focus:border focus:border-academic-navy focus:bg-surface-primary focus:px-4 focus:py-2 focus:text-sm focus:font-medium focus:text-academic-navy print:hidden"
      >
        Skip to main content
      </a>

      <PortfolioNavigation profile={{
        displayName: profile.displayName, subtitle: profile.subtitle,
        location: profile.location, cvPath: profile.cvPath,
      }}>
        <div className="min-w-0">
          <main id="main-content" className="min-w-0">
            <HeroHeader />
            <SelectedHighlights />
            {sections.map(({ id, label }, index) => {
              const Content = content[id];
              return (
                <section key={id} id={id} tabIndex={-1} aria-labelledby={`${id}-heading`}
                  className={`scroll-mt-20 pb-14 ${id === "overview" ? "pt-0" : "pt-14"}`}>
                  <div className="print-keep-with-next mb-6 flex items-baseline justify-between gap-4 border-t-2 border-academic-navy pt-3 print:mb-3 print:pb-1">
                    <h2 id={`${id}-heading`} className="font-serif text-[1.65rem] leading-tight font-normal text-academic-navy sm:text-[2.1rem]">{label}</h2>
                    <span aria-hidden="true" className="font-mono text-xs text-ink-muted">{String(index + 1).padStart(2, "0")}</span>
                  </div>
                  <Suspense fallback={null}>
                    <Content />
                  </Suspense>
                </section>
              );
            })}

          </main>
          <footer className="mt-8 border-t border-academic-border pt-6 pb-10 text-xs text-ink-muted">
            <div className="flex flex-col justify-between gap-2 sm:flex-row sm:items-center">
              <p>
                {profile.displayName} · {profile.location}
              </p>
              <p className="font-mono text-[11px]">
                {profile.referencesNote}
              </p>
              <a href="#privacy-responsible-use" className="no-print underline">Privacy &amp; Responsible Use</a>
            </div>
            <PrivacyStatement />
          </footer>
        </div>
      </PortfolioNavigation>
    </div>
  );
}
