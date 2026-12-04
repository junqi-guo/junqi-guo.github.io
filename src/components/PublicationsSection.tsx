"use client";

import { useEffect, useMemo, useRef, useState, type KeyboardEvent } from "react";
import { flushSync } from "react-dom";
import {
  conferencePapers,
  journalArticles,
  publications,
  type Publication,
  type PublicationTopic,
} from "@/data/publications";
import { selectedPublications } from "@/data/selectedPublications";
import { generateBibtex } from "@/lib/bibtex";
import { displayPublicationAuthor, publicationDoiUrl } from "@/lib/publicationCitation";
import {
  defaultPublicationFilters,
  findPublications,
  publicationIndexOptions,
  publicationMetricLabels,
  publicationQuartileOptions,
  publicationYears,
  sortPublications,
  type PublicationFilters,
  type PublicationSort,
} from "@/lib/publicationDiscovery";

type TypeFilter = PublicationFilters["type"];
type TopicFilter = "all" | PublicationTopic;

interface TopicOption {
  value: TopicFilter;
  label: string;
}

const TOPIC_OPTIONS: TopicOption[] = [
  { value: "all", label: "All Topics" },
  {
    value: "AI in Education",
    label: "AI in Education & Classroom Analytics",
  },
  {
    value: "Wearable Sensing & Health",
    label: "Wearable Sensing & Physiological Signals",
  },
  {
    value: "Privacy, Security & IoT",
    label: "Privacy, IoT & Networks",
  },
  {
    value: "Computer Vision & Signal Processing",
    label: "Computer Vision & Image Processing",
  },
];

const JOURNAL_INDEX_MAP = new Map<string, number>(
  journalArticles.map((pub, idx) => [pub.id, idx + 1])
);

const CONFERENCE_INDEX_MAP = new Map<string, number>(
  conferencePapers.map((pub, idx) => [pub.id, idx + 1])
);

const typeTabs: Array<{ value: TypeFilter; label: string; count: number }> = [
  { value: "all", label: "All", count: publications.length },
  { value: "journal", label: "Journal Articles", count: journalArticles.length },
  { value: "conference", label: "Conference Papers", count: conferencePapers.length },
];

const selectStyle = "mt-1 block w-full border border-academic-border bg-surface-primary px-2 py-1.5 text-xs text-ink-primary";

interface PublicationItemProps {
  pub: Publication;
  code: string;
  isBibtexOpen: boolean;
  isCopied: boolean;
  matchesFilters: boolean;
  onToggleBibtex: (id: string) => void;
  onCopyBibtex: (pub: Publication) => void;
}

function PublicationItem({
  pub,
  code,
  isBibtexOpen,
  isCopied,
  matchesFilters,
  onToggleBibtex,
  onCopyBibtex,
}: PublicationItemProps) {
  const bibtexText = useMemo(
    () => (isBibtexOpen ? generateBibtex(pub) : ""),
    [isBibtexOpen, pub]
  );
  const doiUrl = publicationDoiUrl(pub.doi);

  return (
    <li id={`publication-${pub.id}`} tabIndex={-1}
      className={`print-atomic scroll-mt-20 py-4 print:py-2 ${matchesFilters ? "" : "hidden print:list-item"}`}>
      <div className="flex items-start gap-3 sm:gap-4 print:gap-2.5">
        <span className="mt-0.5 w-8 shrink-0 sm:w-9 font-mono text-xs text-ink-muted print:w-7 print:text-[8pt]">
          [{code}]
        </span>

        <div className="min-w-0 flex-1">
          {/* Title & Year */}
          <div className="flex flex-col justify-between gap-1 sm:flex-row sm:items-baseline sm:gap-4 print:flex-row print:items-baseline print:gap-3">
            <h4 className="font-serif text-[1.06rem] font-medium leading-snug text-ink-primary print:text-[9.5pt]">
              {pub.title}
            </h4>
            <span className="shrink-0 font-mono text-xs text-academic-navy print:text-[8pt]">
              {pub.year}
            </span>
          </div>

          {/* Authors */}
          <p className="mt-1 text-[13px] leading-relaxed text-ink-muted print:mt-0.5 print:text-[8.25pt] print:leading-snug">
            {pub.authors.map((author, idx) => {
              const name = displayPublicationAuthor(author);
              const separator = idx > 0 ? ", " : "";
              if (name !== "Junqi Guo") return separator + name;
              return (
                <span key={`${pub.id}-${author}-${idx}`}>
                  {separator}<strong className="font-semibold text-ink-primary">
                    {name}{pub.correspondingAuthor && (pub.correspondenceVerified ? "*" : "†")}
                  </strong>
                </span>
              );
            })}
          </p>

          {/* Venue */}
          <p className="mt-1 [overflow-wrap:anywhere] text-[13px] leading-relaxed text-ink-primary/90 print:mt-0.5 print:text-[8.25pt] print:leading-snug">
            <span className="italic">{pub.venue}</span>
            {pub.volume
              ? `, ${pub.volume}${pub.issue ? `(${pub.issue})` : ""}`
              : ""}
            {pub.pages ? `, pp. ${pub.pages}` : ""}
            {pub.articleNumber ? `, Article ${pub.articleNumber}` : ""}, {pub.year}.
            {pub.onlinePublicationYear && ` Online ${pub.onlinePublicationYear}.`}
            {pub.conferenceYear && ` Conference: ${pub.venueShort ?? pub.venue} ${pub.conferenceYear}.`}
          </p>

          {/* Recorded metrics, DOI, and BibTeX actions */}
          <div className="mt-2.5 flex flex-wrap items-center gap-x-2 gap-y-2 print:mt-1 print:gap-x-1.5 print:gap-y-1">
            {publicationMetricLabels(pub).map((label) => (
              <span
                key={label}
                className="bg-surface-secondary px-1.5 py-0.5 font-sans text-xs text-ink-primary print:bg-transparent print:px-1 print:py-0 print:text-[7.5pt]"
              >
                {label}
              </span>
            ))}

            {doiUrl && (
              <a
                href={doiUrl}
                target="_blank"
                rel="noopener noreferrer"
                data-print-url-shown="true"
                className="max-w-full [overflow-wrap:anywhere] font-mono text-[11px] text-academic-navy hover:underline print:text-[7.75pt]"
              >
                <span className="print:hidden">DOI: {pub.doi}</span>
                <span className="hidden print:inline">{doiUrl}</span>
              </a>
            )}

            <span
              className="no-print hidden h-3 w-px bg-academic-border sm:inline-block print:hidden"
              aria-hidden="true"
            />

            <button
              type="button"
              onClick={() => onToggleBibtex(pub.id)}
              aria-expanded={isBibtexOpen}
              className={`no-print border px-2 py-0.5 font-mono text-[11px] print:hidden ${
                isBibtexOpen
                  ? "border-academic-navy bg-academic-navy text-white"
                  : "border-academic-border bg-surface-primary text-ink-muted hover:border-academic-navy hover:text-academic-navy"
              }`}
            >
              {isBibtexOpen ? "Hide BibTeX" : "Show BibTeX"}
            </button>

            <button
              type="button"
              onClick={() => onCopyBibtex(pub)}
              className={`no-print border px-2 py-0.5 font-mono text-[11px] print:hidden ${
                isCopied
                  ? "border-academic-navy bg-surface-secondary font-medium text-academic-navy"
                  : "border-academic-border bg-surface-primary text-ink-muted hover:border-academic-navy hover:text-academic-navy"
              }`}
            >
              {isCopied ? "Citation Copied" : "Copy BibTeX"}
            </button>
          </div>

          {/* Expandable BibTeX Code Block */}
          {isBibtexOpen && (
            <div className="no-print mt-3 border border-academic-border bg-surface-secondary p-3.5 print:hidden">
              <pre
                tabIndex={0}
                role="region"
                aria-label={`BibTeX for ${pub.title}`}
                className="overflow-x-auto font-mono text-[11.5px] leading-relaxed text-ink-primary"
              >
                <code>{bibtexText}</code>
              </pre>
            </div>
          )}
        </div>
      </div>
    </li>
  );
}

export function PublicationsSection() {
  const [filters, setFilters] = useState(defaultPublicationFilters);
  const [sort, setSort] = useState<PublicationSort>("newest");
  const [expandedIds, setExpandedIds] = useState<Set<string>>(() => new Set());
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const copyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current) {
        clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  const matches = useMemo(() => findPublications(filters), [filters]);
  const matchingIds = useMemo(() => new Set(matches.map(({ id }) => id)), [matches]);
  const matchingJournalCount = matches.filter(({ type }) => type === "journal").length;
  const publicationGroups = useMemo(() => [
    { label: "Journal Articles", code: "J", records: sortPublications(journalArticles, sort), indices: JOURNAL_INDEX_MAP },
    { label: "Selected Conference Papers", code: "C", records: sortPublications(conferencePapers, sort), indices: CONFERENCE_INDEX_MAP },
  ], [sort]);

  const totalMatches = matches.length;
  const hasActiveFilters = filters.type !== "all" || filters.topic !== "all" ||
    filters.indexing.length > 0 || filters.quartile !== "all" || filters.year !== "all" ||
    filters.query.trim().length > 0 || sort !== "newest";

  function updateFilters(update: Partial<PublicationFilters>) {
    setFilters((current) => ({ ...current, ...update }));
  }

  function handleTypeKey(event: KeyboardEvent<HTMLButtonElement>, index: number) {
    let next: number;
    switch (event.key) {
      case "ArrowLeft": next = (index - 1 + typeTabs.length) % typeTabs.length; break;
      case "ArrowRight": next = (index + 1) % typeTabs.length; break;
      case "Home": next = 0; break;
      case "End": next = typeTabs.length - 1; break;
      default: return;
    }
    event.preventDefault();
    const { value } = typeTabs[next];
    updateFilters({ type: value });
    document.getElementById(`publication-type-${value}`)?.focus();
  }

  const handleToggleBibtex = (id: string) => {
    setExpandedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) {
        next.delete(id);
      } else {
        next.add(id);
      }
      return next;
    });
  };

  const handleCopyBibtex = async (pub: Publication) => {
    const bibtex = generateBibtex(pub);
    let copied = false;

    if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
      try {
        await navigator.clipboard.writeText(bibtex);
        copied = true;
      } catch {
        copied = false;
      }
    }

    if (!copied && typeof document !== "undefined") {
      const textarea = document.createElement("textarea");
      try {
        textarea.value = bibtex;
        textarea.setAttribute("readonly", "");
        textarea.style.position = "fixed";
        textarea.style.opacity = "0";
        document.body.appendChild(textarea);
        textarea.select();
        copied = document.execCommand("copy");
      } catch {
        copied = false;
      } finally {
        textarea.remove();
      }
    }

    if (copied) {
      setCopiedId(pub.id);
      if (copyTimerRef.current) {
        clearTimeout(copyTimerRef.current);
      }
      copyTimerRef.current = setTimeout(() => {
        setCopiedId((current) => (current === pub.id ? null : current));
      }, 2000);
    }
  };

  const handleResetFilters = () => {
    setFilters(defaultPublicationFilters);
    setSort("newest");
    document.getElementById("pub-search")?.focus({ preventScroll: true });
  };

  return (
    <>
      {/* Scholarly Summary Header */}
      <div className="flex flex-wrap items-baseline justify-between gap-2 text-sm text-ink-muted print:text-[8.75pt]">
        <p>
          <span className="font-medium text-ink-primary">
            {publications.length} publications
          </span>{" "}
          ({journalArticles.length} journal articles, {conferencePapers.length}{" "}
          selected conference papers, 2015–2025).
        </p>
        <span className="font-mono text-[11px] text-ink-muted">
          * Verified corresponding author · † Original corresponding author designation pending verification
        </span>
      </div>

      <p className="mt-2 text-xs leading-relaxed text-ink-muted print:text-[7.75pt]">
        The original publication records supplied the metrics and indexing labels.
        Independent verification is pending. Impact factors and JCR quartiles can
        vary by year and subject category.
      </p>

      <div className="no-print mt-6">
        <h3 id="selected-publications" tabIndex={-1} className="scroll-mt-20 font-serif text-lg font-medium text-ink-primary">
          Selected Publications
        </h3>
        <div className="mt-2 grid gap-x-6 divide-y divide-academic-border border-y border-academic-border sm:grid-cols-2 sm:divide-y-0">
          {selectedPublications.map(({ publication, area }) => (
            <article key={publication.id} id={`selected-${publication.id}`} tabIndex={-1}
              className="scroll-mt-20 py-3 sm:border-b sm:border-academic-border sm:nth-last-[-n+2]:border-b-0">
              <p className="text-xs text-ink-muted">{area} · {publication.year}</p>
              <a href={`#publication-${publication.id}`}
                onClick={() => {
                  if (!matchingIds.has(publication.id)) flushSync(() => setFilters(defaultPublicationFilters));
                }}
                className="mt-1 block wrap-anywhere font-serif text-base leading-snug underline decoration-academic-border hover:decoration-current">
                {publication.title}
              </a>
            </article>
          ))}
        </div>
      </div>

      {/* Filter & Search Controls */}
      <div className="no-print mt-5 space-y-4 border-y border-academic-border bg-surface-secondary p-4 sm:p-5 print:hidden">
        {/* Row 1: Type Tabs + Keyword Search */}
        <div className="flex flex-col justify-between gap-3 md:flex-row md:items-center">
          <div
            role="tablist"
            aria-label="Filter publications by type"
            className="flex flex-wrap gap-1.5"
          >
            {typeTabs.map((tab, index) => {
              const selected = filters.type === tab.value;
              return (
                <button
                  key={tab.value}
                  type="button"
                  role="tab"
                  id={`publication-type-${tab.value}`}
                  aria-selected={selected}
                  aria-controls="publication-results"
                  tabIndex={selected ? 0 : -1}
                  onClick={() => updateFilters({ type: tab.value })}
                  onKeyDown={(event) => handleTypeKey(event, index)}
                  className={`border px-3 py-1.5 text-xs font-medium transition-colors ${
                    selected
                      ? "border-academic-navy bg-academic-navy text-white"
                      : "border-academic-border bg-surface-primary text-ink-muted hover:border-academic-navy/50 hover:text-ink-primary"
                  }`}
                >
                  {tab.label}{" "}
                  <span
                    className={`font-mono text-[11px] ${
                      selected ? "text-white/85" : "text-ink-muted"
                    }`}
                  >
                    ({tab.count})
                  </span>
                </button>
              );
            })}
          </div>

          <div className="relative w-full md:max-w-64">
            <label htmlFor="pub-search" className="sr-only">
              Search publications by title, author, venue, year, DOI, metric, or topic
            </label>
            <input
              id="pub-search"
              type="text"
              value={filters.query}
              onChange={(e) => updateFilters({ query: e.target.value })}
              placeholder="Search publications and metrics"
              className="w-full border border-academic-border bg-surface-primary py-1.5 pr-14 pl-3 text-xs text-ink-primary placeholder:text-ink-muted focus:border-academic-navy focus:outline-none"
            />
            {filters.query.trim().length > 0 && (
              <button
                type="button"
                onClick={() => {
                  updateFilters({ query: "" });
                  document.getElementById("pub-search")?.focus();
                }}
                className="absolute top-1/2 right-2 -translate-y-1/2 font-mono text-[11px] text-ink-muted hover:text-academic-navy"
              >
                Clear
              </button>
            )}
          </div>
        </div>

        {/* Row 2: Research Theme Filters */}
        <div className="border-t border-academic-border/80 pt-3.5">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="mr-1 font-mono text-[10.5px] uppercase tracking-wider text-ink-muted">
              Research topic
            </span>
            {TOPIC_OPTIONS.map((topic) => {
              const selected = filters.topic === topic.value;
              return (
                <button
                  key={topic.value}
                  type="button"
                  aria-pressed={selected}
                  onClick={() => updateFilters({ topic: topic.value })}
                  className={`border px-2.5 py-1 text-xs transition-colors ${
                    selected
                      ? "border-academic-navy bg-surface-primary font-medium text-academic-navy"
                      : "border-academic-border bg-surface-primary/60 text-ink-muted hover:border-ink-muted/50 hover:text-ink-primary"
                  }`}
                >
                  {topic.label}
                </button>
              );
            })}
          </div>
        </div>

        <fieldset className="min-w-0 border-t border-academic-border/80 pt-2">
          <legend className="pr-2 text-xs font-medium text-ink-muted">Recorded indexing labels</legend>
          <div className="flex flex-wrap gap-x-4 gap-y-1">
            {publicationIndexOptions.map((label) => (
              <label key={label} className="inline-flex min-h-7 items-center gap-1.5 text-xs">
                <input type="checkbox" checked={filters.indexing.includes(label)}
                  onChange={(event) => updateFilters({
                    indexing: event.target.checked
                      ? [...filters.indexing, label]
                      : filters.indexing.filter((index) => index !== label),
                  })}
                  className="accent-academic-navy" />
                {label}
              </label>
            ))}
          </div>
        </fieldset>

        <div className="grid gap-3 sm:grid-cols-3">
          <label className="text-xs font-medium text-ink-muted">
            Recorded JCR quartile
            <select value={filters.quartile} className={selectStyle}
              onChange={(event) => updateFilters({ quartile: event.target.value as PublicationFilters["quartile"] })}>
              <option value="all">All quartiles</option>
              {publicationQuartileOptions.map((quartile) => (
                <option key={quartile} value={quartile}>{quartile === "unspecified" ? "Unspecified" : quartile.slice(4)}</option>
              ))}
            </select>
          </label>
          <label className="text-xs font-medium text-ink-muted">
            Publication year
            <select value={filters.year} className={selectStyle}
              onChange={(event) => updateFilters({ year: event.target.value === "all" ? "all" : Number(event.target.value) })}>
              <option value="all">All years</option>
              {publicationYears.map((year) => <option key={year}>{year}</option>)}
            </select>
          </label>
          <label className="text-xs font-medium text-ink-muted">
            Sort within each type
            <select value={sort} className={selectStyle} onChange={(event) => setSort(event.target.value as PublicationSort)}>
              <option value="newest">Newest first</option>
              <option value="oldest">Oldest first</option>
              <option value="title">Title A–Z</option>
            </select>
          </label>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-academic-border/80 pt-3 text-xs">
          <p role="status" className="font-mono text-[11px] text-ink-muted">
            Showing <strong className="text-ink-primary">{totalMatches}</strong> of {publications.length} publications
          </p>
          {hasActiveFilters && (
            <button
              type="button"
              onClick={handleResetFilters}
              className="font-mono text-[11px] text-academic-navy underline-offset-2 hover:underline"
            >
              Clear Filters
            </button>
          )}
        </div>
      </div>

      <span aria-live="polite" className="sr-only print:hidden">{copiedId ? "BibTeX citation copied." : ""}</span>
      <div id="publication-results" role="tabpanel" aria-labelledby={`publication-type-${filters.type}`}>
        {totalMatches === 0 && (
          <div className="no-print mt-6 border border-academic-border bg-surface-primary px-6 py-10 text-center">
            <p className="text-sm text-ink-muted">
              No matching publications found.
            </p>
            <button
              type="button"
              onClick={handleResetFilters}
              className="mt-3 border border-academic-navy px-3.5 py-1.5 font-mono text-xs text-academic-navy transition-colors hover:bg-academic-navy hover:text-white"
            >
              Clear Filters
            </button>
          </div>
        )}

        {publicationGroups.map(({ label, records, indices, code }) => {
          const matchCount = code === "J" ? matchingJournalCount : totalMatches - matchingJournalCount;
          return (
            <div key={code} className={`mt-8 print:mt-3.5 ${matchCount === 0 ? "hidden print:block" : ""}`}>
              <div className="print-keep-with-next mb-2 flex items-baseline justify-between gap-2 print:mb-1">
                <h3 className="font-serif text-lg font-medium text-ink-primary">
                  {label}
                </h3>
                <span className="font-mono text-xs text-ink-muted print:text-[8pt]">
                  <span className="print:hidden">{matchCount} of {records.length}</span>
                  <span className="hidden print:inline">{records.length} of {records.length}</span>
                </span>
              </div>
              <ol className="divide-y divide-academic-border border-y border-academic-border">
                {records.map((pub) => (
                  <PublicationItem
                    key={pub.id}
                    pub={pub}
                    code={`${code}${indices.get(pub.id)}`}
                    isBibtexOpen={expandedIds.has(pub.id)}
                    isCopied={copiedId === pub.id}
                    matchesFilters={matchingIds.has(pub.id)}
                    onToggleBibtex={handleToggleBibtex}
                    onCopyBibtex={handleCopyBibtex}
                  />
                ))}
              </ol>
            </div>
          );
        })}
      </div>
    </>
  );
}
