# Junqi Guo, Ph.D. — Academic Homepage

A static-exported, editorial North American faculty homepage built with **Next.js (App Router)**, **TypeScript**, and **Tailwind CSS**. All scholarly content is strictly separated into typed data modules under `src/data/` so updates to publications, grants, courses, awards, and leadership records require no changes to React UI components.

---

## Architecture Overview

```text
public/
  avatar.jpg                      # Faculty portrait (4:5 vertical framing, object-cover object-top)
  Junqi_Guo_Academic_CV.pdf       # Downloadable full Academic CV

src/
  app/
    globals.css                   # Palette variables, typography tokens, :focus-visible, @media print
    layout.tsx                    # Google Fonts (Newsreader, Inter, JetBrains Mono) & page metadata
    page.tsx                      # Main single-page academic layout
  components/
    SidebarNav.tsx                # Sticky desktop TOC sidebar + sticky mobile section bar
    HeroHeader.tsx                # Portrait, identity, contact info, CV link, 4-column metrics strip
    OverviewSection.tsx           # Academic profile, research interests, appointments, education, skills
    LeadershipSection.tsx         # Academic administration, international affairs, admissions outreach
    ResearchSection.tsx           # Research contributions, applied impact, PI & Core Participant grants
    TeachingSection.tsx           # Courses, awards, teaching reforms, student advising & supervision
    K12OutreachAccordion.tsx      # Collapsible AP/IB, AMC 8/10 & secondary AI workshop module
    ServiceSection.tsx            # Editorial board, committees, conference PC & governance roles
    PublicationsSection.tsx       # Filterable 51-item publication archive with BibTeX export
  data/
    profile.ts                    # Contact info, bio, metrics, appointments, education, skills
    leadership.ts                 # Academic governance & administrative leadership roles
    research.ts                   # Research contributions, applied technology transfer, funded grants
    teaching.ts                   # Courses, awards, teaching reforms, advisees, K-12 STEM outreach
    publications.ts               # Peer-reviewed journal articles & conference papers
    service.ts                    # Editorial, committee, conference, and institutional service
  lib/
    bibtex.ts                     # Valid @article / @inproceedings BibTeX generator
```

---

## Local Development

**Prerequisites:** Node.js LTS (v20+) and npm.

```bash
# 1. Install dependencies (first time only)
npm install

# 2. Start the local development server at http://localhost:3000
npm run dev
```

> **Windows PowerShell note:** If PowerShell blocks `npm.ps1` due to script execution policy, run `npm.cmd run dev`, `npm.cmd run typecheck`, and `npm.cmd run build` instead.

---

## Validation & Static Production Build

This project is configured in `next.config.ts` with `output: "export"` and `images: { unoptimized: true }` for pure static hosting.

```bash
# TypeScript typecheck
npm run typecheck

# ESLint check
npm run lint

# Generate static production files into ./out/
npm run build
```

Deploy the generated `out/` folder to any static host (GitHub Pages, Cloudflare Pages, Netlify, Vercel, or an institutional web server).

---

## Updating Static Assets

1. **Replace the portrait photo:** Overwrite `public/avatar.jpg` with a new portrait image using the same filename.
   - Recommended framing: vertical (`4:5` or `2:3`) head-and-shoulders studio portrait. The layout uses `aspect-[4/5] object-cover object-top` to keep the head and shoulders centered with balanced headroom.
2. **Update the downloadable CV:** Overwrite `public/Junqi_Guo_Academic_CV.pdf` using the same filename. If you rename the file, update `cvPath` in `src/data/profile.ts`.

---

## Updating Academic Content (`src/data/`)

All content is strongly typed with TypeScript. Edit any file below and run `npm run typecheck && npm run build` to verify before deploying:

| File | What to Edit |
| :--- | :--- |
| `src/data/profile.ts` | Display name, subtitle, location, email, 4 institutional metrics, scholarly bio paragraphs, research interests, appointments, education, and technical skills. |
| `src/data/leadership.ts` | Administrative leadership roles (`leadershipRoles`), structured governance pillars (e.g., Vice Dean), and bullet points. |
| `src/data/research.ts` | Core research contributions (`researchContributions`), applied research & technology transfer highlights (`appliedImpactCases`), and funded grants (`fundedGrants` — automatically grouped by `role: "Principal Investigator"` vs. `"Core Participant"`). |
| `src/data/teaching.ts` | Undergraduate/graduate courses, teaching awards (automatically grouped into Provincial/Ministerial vs. University-level), teaching reform projects, graduate/undergraduate advisees, and AP/IB + STEM outreach details (`k12StemOutreach`). |
| `src/data/publications.ts` | Add journal articles to `journalArticles` (`type: "journal"`) or conference papers to `conferencePapers` (`type: "conference"`). Counts, filters, DOI links, and BibTeX entries update automatically. |
| `src/data/service.ts` | Add or edit editorial board, committee, conference PC, and university governance roles (`serviceEntries`). |

### Example: Adding a New Journal Article (`src/data/publications.ts`)

Add an object to the top of `journalArticles`:

```ts
{
  id: "j-2026-guo-example",
  title: "Paper Title Here",
  authors: ["Junqi Guo", "Coauthor Name"],
  firstAuthor: true,
  correspondingAuthor: false,
  venue: "Journal Name",
  venueShort: "JNAME",
  year: 2026,
  type: "journal",
  volume: "12",
  issue: "1",
  pages: "1–15",
  doi: "10.1000/example.2026.0001",
  indexing: ["SCI"],
  jcrQuartile: "JCR-Q1",
  impactFactor: 5.2,
  topics: ["AI in Education"],
}
```

---

## Print & PDF Dossier Export

Press `Ctrl+P` (Windows/Linux) or `Cmd+P` (macOS) from any browser to print or save the page as a formal PDF dossier. The `@media print` rules in `src/app/globals.css` automatically:
- Hide the sticky sidebar, mobile top bar, search/filter controls, and BibTeX buttons.
- Expand the layout to full-width single-column black-on-white typography.
- Prevent awkward page splits inside citations, table rows, and cards while repeating table headers across pages.
- Print full `https://doi.org/...` URLs for all DOI-linked publications.
