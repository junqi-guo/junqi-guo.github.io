# Junqi Guo, Ph.D. — Academic & Professional Portfolio

**AI Researcher · Academic Leader · STEM Educator**

Former Professor and Vice Dean, Faculty of Artificial Intelligence, Beijing Normal University. Based in Ontario, Canada.

The portfolio prioritizes educational AI research, academic leadership and curriculum innovation, AI and STEM education, and AI-powered software development, in that order.

A statically exported academic and professional portfolio built with **Next.js (App Router)**, **TypeScript**, and **Tailwind CSS**. Scholarly content lives in typed data modules under `src/data/`, so publications, grants, courses, awards, and leadership records can be updated separately from React components.

---

## Architecture Overview

```text
public/
  avatar.jpg                      # Faculty portrait (4:5 vertical framing, object-cover object-top)
  Junqi_Guo_Academic_CV.pdf       # Downloadable full Academic CV
  Junqi_Guo_Professional_Resume.pdf # Two-page Professional Resume
  academic-portfolio.jpg         # Static sharing image used by the canonical homepage

src/
  app/
    globals.css                   # Palette variables, typography tokens, :focus-visible, @media print
    layout.tsx                    # Portfolio metadata and structured academic identity
    page.tsx                      # Main single-page academic layout
  components/
    SidebarNav.tsx                # Sticky desktop sidebar and mobile section menu
    HeroHeader.tsx                # Portrait, professional identity, and primary links
    SelectedHighlights.tsx        # Six achievements grouped by research, leadership, and teaching
    OverviewSection.tsx           # Academic profile, research interests, appointments, education, skills
    LeadershipSection.tsx         # Academic administration, international affairs, admissions outreach
    ResearchSection.tsx           # Research contributions, applied impact, PI & Core Participant grants
    TeachingSection.tsx           # Courses, awards, teaching reforms, student advising & supervision
    TeachingExpertise.tsx         # CS and EE expertise with links to actual university courses
    StemEducationSection.tsx      # AI & STEM Education curriculum, sample workshops, and collaboration
    ProjectsSection.tsx           # Project design goals, development status, and creator attribution
    ServiceSection.tsx            # Editorial board, committees, conference PC & governance roles
    PublicationsSection.tsx       # Filterable 51-item publication archive with BibTeX export
    ContactSection.tsx            # PDF previews, downloads, verified profiles, and contact
  data/
    career.ts                     # Professional website, verified profile links, and resume path
    navigation.ts                 # Ordered section registry shared by the page and menus
    profile.ts                    # Contact info, bio, appointments, education, skills
    leadership.ts                 # Academic governance & administrative leadership roles
    research.ts                   # Research contributions, applied technology transfer, funded grants
    teaching.ts                   # Courses, awards, teaching reforms, advisees, K–12 outreach records
    stemCurriculum.ts             # Proposed workshops, official AP status, and collaboration topics
    projects.ts                   # Shared project summaries and release information
    publications.ts               # Journal articles and conference papers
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

### Regenerating the professional PDFs

Run this from the repository root after updating verified website data. The generator requires Node.js with the installed project dependencies, Python with ReportLab, and Arial regular, bold, and italic TrueType fonts. On Windows it uses the system Fonts folder. Elsewhere, supply the folder with `--font-dir`.

```bash
python scripts/build-professional-documents.py --output-dir build/professional-documents
```

The generator reads the shared TypeScript records through `scripts/professional-document-data.mjs`. The CV includes the full publication archive. The resume uses selected achievements and references the same records. For copy or layout changes, edit `scripts/build-professional-documents.py`.

Before replacing the two files in `public/`, back up the previous PDFs outside the repository, compare extracted text and link targets with the approved records, and render every page. Preserve the public filenames so old links continue to work. Keep unverified profile links and private evidence in the private audit directory.

### Public privacy and sharing

Use Ontario, Canada as the current public location. Keep private contact details and identified mentorship records outside the repository. The public mentoring summaries retain the supervision counts, research topics, and academic distinctions.

The canonical site address is configured in `src/data/career.ts`. The homepage carries Person JSON-LD and Open Graph metadata, and the export includes a one-URL sitemap. The robots policy follows the existing site. Owner approval is required before changing that policy or submitting the site for indexing.

Regenerate the text-only sharing image with `python scripts/build-social-card.py`. It uses Pillow, Node.js with the project dependencies, and Arial and Georgia fonts. Use `--font-dir` when the fonts are stored outside the Windows Fonts folder.

---

## Updating Academic Content (`src/data/`)

All content is strongly typed with TypeScript. Edit any file below and run `npm run typecheck && npm run build` to verify before deploying:

| File | What to Edit |
| :--- | :--- |
| `src/data/profile.ts` | Display name, subtitle, approved public location, professional email, research interests, appointments, education, and technical skills. |
| `src/data/navigation.ts` | Labels, reading order, and enablement for portfolio sections. Keep existing anchor IDs stable. |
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

## Screen typography and assets

Screen headings use Georgia. Body text uses the self-hosted Inter Latin variable font in `public/fonts`, accompanied by its SIL Open Font License. System fonts cover other scripts. The hero uses a small WebP on phones and the approved JPEG on larger screens. Use the design tokens in `src/app/globals.css` and preserve the separate print rules when changing the screen layout.

## Verified project evidence

The Projects & Live Demos records support optional reviewed evidence in `src/data/projects.ts`. Add only authorized public material. Supply local screenshots with intrinsic dimensions, descriptive alt text and captions. Use verified HTTPS destinations for demos, public repositories and sources. Empty evidence produces no public controls or media. Independent software and private sources stay in their own repositories. The V2.0 candidate can proceed through historical privacy review and separate release authorization while software integration awaits V2.1.
