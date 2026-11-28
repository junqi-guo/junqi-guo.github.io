import { HeroHeader } from "@/components/HeroHeader";
import { LeadershipSection } from "@/components/LeadershipSection";
import { OverviewSection } from "@/components/OverviewSection";
import { PublicationsSection } from "@/components/PublicationsSection";
import { ResearchSection } from "@/components/ResearchSection";
import { ServiceSection } from "@/components/ServiceSection";
import {
  DesktopSidebarNav,
  MobileSectionBar,
} from "@/components/SidebarNav";
import { TeachingSection } from "@/components/TeachingSection";
import { profile } from "@/data/profile";

export default function HomePage() {
  return (
    <div className="min-h-screen bg-surface-primary text-ink-primary">
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:top-3 focus:left-3 focus:z-50 focus:border focus:border-academic-navy focus:bg-surface-primary focus:px-4 focus:py-2 focus:text-sm focus:font-medium focus:text-academic-navy print:hidden"
      >
        Skip to main content
      </a>

      {/* Clean sticky top section bar on mobile */}
      <MobileSectionBar />

      {/* Authoritative North American senior faculty layout */}
      <div className="mx-auto max-w-6xl px-5 py-10 sm:px-8 lg:grid lg:grid-cols-[240px_1fr] lg:gap-12 lg:py-14 print:block print:max-w-none print:p-0">
        <DesktopSidebarNav />

        <main id="main-content" className="min-w-0">
          <HeroHeader />
          <OverviewSection />
          <LeadershipSection />
          <ResearchSection />
          <TeachingSection />
          <ServiceSection />
          <PublicationsSection />

          <footer className="mt-8 border-t border-academic-border pt-6 pb-10 text-xs text-ink-muted">
            <div className="flex flex-col justify-between gap-2 sm:flex-row sm:items-center">
              <p>
                {profile.displayName} · {profile.location}
              </p>
              <p className="font-mono text-[11px]">
                References: {profile.referencesNote}
              </p>
            </div>
          </footer>
        </main>
      </div>
    </div>
  );
}
