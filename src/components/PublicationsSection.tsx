"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import {
  conferencePapers,
  journalArticles,
  publications,
  type Publication,
  type PublicationTopic,
  type PublicationType,
} from "@/data/publications";
import { generateBibtex } from "@/lib/bibtex";

type TypeFilter = "all" | PublicationType;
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

function matchesQuery(pub: Publication, query: string): boolean {
  const q = query.trim().toLowerCase();
  if (!q) return true;
  const haystack = [
    pub.title,
    pub.authors.join(" "),
    pub.venue,
    pub.venueShort ?? "",
    String(pub.year),
    pub.doi ?? "",
    pub.indexing.join(" "),
    pub.jcrQuartile ?? "",
    pub.topics.join(" "),
  ]
    .join(" ")
    .toLowerCase();
  return haystack.includes(q);
}

interface PublicationItemProps {
  pub: Publication;
  code: string;
  isBibtexOpen: boolean;
  isCopied: boolean;
  onToggleBibtex: (id: string) => void;
  onCopyBibtex: (pub: Publication) => void;
}

function PublicationItem({
  pub,
  code,
  isBibtexOpen,
  isCopied,
  onToggleBibtex,
  onCopyBibtex,
}: PublicationItemProps) {
  const bibtexText = useMemo(
    () => (isBibtexOpen ? generateBibtex(pub) : ""),
    [isBibtexOpen, pub]
  );

  return (
    <li className="print-atomic py-4 print:py-2">
      <div className="flex items-start gap-3 sm:gap-4 print:gap-2.5">
        <span className="mt-0.5 w-9 shrink-0 font-mono text-xs text-ink-muted print:w-7 print:text-[8pt]">
          [{code}]
        </span>

        <div className="min-w-0 flex-1">
          {/* Title & Year */}
          <div className="flex flex-col justify-between gap-1 sm:flex-row sm:items-baseline sm:gap-4 print:flex-row print:items-baseline print:gap-3">
            <h4 className="font-serif text-[15.5px] font-medium leading-snug text-ink-primary print:text-[9.5pt]">
              {pub.title}
            </h4>
            <span className="shrink-0 font-mono text-xs text-academic-navy print:text-[8pt]">
              {pub.year}
            </span>
          </div>

          {/* Authors */}
          <p className="mt-1 text-xs leading-relaxed text-ink-muted print:mt-0.5 print:text-[8.25pt] print:leading-snug">
            {pub.authors.map((author, idx) => {
              const isSelf = author === "Junqi Guo";
              const suffix = isSelf && pub.correspondingAuthor ? "*" : "";
              return (
                <span key={`${pub.id}-${author}-${idx}`}>
                  {idx > 0 ? ", " : ""}
                  {isSelf ? (
                    <strong className="font-semibold text-ink-primary">
                      {author}
                      {suffix}
                    </strong>
                  ) : (
                    author
                  )}
                </span>
              );
            })}
          </p>

          {/* Venue */}
          <p className="mt-1 text-xs leading-relaxed text-ink-primary/90 print:mt-0.5 print:text-[8.25pt] print:leading-snug">
            <span className="italic">{pub.venue}</span>
            {pub.volume
              ? `, ${pub.volume}${pub.issue ? `(${pub.issue})` : ""}`
              : ""}
            {pub.pages ? `, pp. ${pub.pages}` : ""}, {pub.year}.
          </p>

          {/* Indexing badges, DOI, and BibTeX actions */}
          <div className="mt-2.5 flex flex-wrap items-center gap-x-2 gap-y-2 print:mt-1 print:gap-x-1.5 print:gap-y-1">
            {pub.indexing.map((idxTag) => (
              <span
                key={idxTag}
                className="border border-academic-border bg-surface-secondary px-1.5 py-0.5 font-mono text-[10.5px] text-ink-primary print:bg-transparent print:px-1 print:py-0 print:text-[7.5pt]"
              >
                {idxTag}
              </span>
            ))}

            {pub.jcrQuartile && (
              <span className="border border-academic-navy/25 bg-surface-secondary px-1.5 py-0.5 font-mono text-[10.5px] text-academic-navy print:bg-transparent print:px-1 print:py-0 print:text-[7.5pt]">
                {pub.jcrQuartile}
              </span>
            )}

            {pub.impactFactor !== undefined && (
              <span className="border border-academic-border bg-surface-primary px-1.5 py-0.5 font-mono text-[10.5px] text-ink-muted print:px-1 print:py-0 print:text-[7.5pt]">
                IF {pub.impactFactor}
              </span>
            )}

            {pub.doi && (
              <a
                href={`https://doi.org/${pub.doi}`}
                target="_blank"
                rel="noopener noreferrer"
                data-print-url-shown="true"
                className="font-mono text-[11px] text-academic-navy hover:underline print:text-[7.75pt]"
              >
                <span className="print:hidden">DOI: {pub.doi}</span>
                <span className="hidden print:inline">
                  https://doi.org/{pub.doi}
                </span>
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
              className={`no-print border px-2 py-0.5 font-mono text-[11px] transition-colors print:hidden ${
                isBibtexOpen
                  ? "border-academic-navy bg-academic-navy text-white"
                  : "border-academic-border bg-surface-primary text-ink-muted hover:border-academic-navy hover:text-academic-navy"
              }`}
            >
              {isBibtexOpen ? "Hide BibTeX" : "BibTeX"}
            </button>

            <button
              type="button"
              onClick={() => onCopyBibtex(pub)}
              className={`no-print border px-2 py-0.5 font-mono text-[11px] transition-colors print:hidden ${
                isCopied
                  ? "border-academic-navy bg-surface-secondary font-medium text-academic-navy"
                  : "border-academic-border bg-surface-primary text-ink-muted hover:border-academic-navy hover:text-academic-navy"
              }`}
            >
              {isCopied ? "Copied" : "Copy BibTeX"}
            </button>
          </div>

          {/* Expandable BibTeX Code Block */}
          {isBibtexOpen && (
            <div className="no-print mt-3 border border-academic-border bg-surface-secondary p-3.5 print:hidden">
              <pre className="overflow-x-auto font-mono text-[11.5px] leading-relaxed text-ink-primary">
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
  const [typeFilter, setTypeFilter] = useState<TypeFilter>("all");
  const [topicFilter, setTopicFilter] = useState<TopicFilter>("all");
  const [searchQuery, setSearchQuery] = useState<string>("");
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

  const filteredJournals = useMemo(() => {
    if (typeFilter === "conference") return [];
    return journalArticles.filter((pub) => {
      const topicOk =
        topicFilter === "all" || pub.topics.includes(topicFilter);
      return topicOk && matchesQuery(pub, searchQuery);
    });
  }, [typeFilter, topicFilter, searchQuery]);

  const filteredConferences = useMemo(() => {
    if (typeFilter === "journal") return [];
    return conferencePapers.filter((pub) => {
      const topicOk =
        topicFilter === "all" || pub.topics.includes(topicFilter);
      return topicOk && matchesQuery(pub, searchQuery);
    });
  }, [typeFilter, topicFilter, searchQuery]);

  const totalMatches = filteredJournals.length + filteredConferences.length;
  const hasActiveFilters =
    typeFilter !== "all" ||
    topicFilter !== "all" ||
    searchQuery.trim().length > 0;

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
      try {
        const textarea = document.createElement("textarea");
        textarea.value = bibtex;
        textarea.setAttribute("readonly", "");
        textarea.style.position = "fixed";
        textarea.style.opacity = "0";
        document.body.appendChild(textarea);
        textarea.select();
        document.execCommand("copy");
        document.body.removeChild(textarea);
        copied = true;
      } catch {
        copied = false;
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
    setTypeFilter("all");
    setTopicFilter("all");
    setSearchQuery("");
  };

  const typeTabs: Array<{ value: TypeFilter; label: string; count: number }> = [
    { value: "all", label: "All", count: publications.length },
    {
      value: "journal",
      label: "Journal Articles",
      count: journalArticles.length,
    },
    {
      value: "conference",
      label: "Conference Papers",
      count: conferencePapers.length,
    },
  ];

  return (
    <section id="publications" className="scroll-mt-20 py-14">
      <div className="print-keep-with-next mb-6 flex items-baseline justify-between gap-4 border-b border-academic-border pb-3 print:mb-3 print:pb-1.5">
        <h2 className="font-serif text-2xl font-medium text-ink-primary sm:text-[1.75rem]">
          Publications
        </h2>
        <span className="font-mono text-xs text-ink-muted">06</span>
      </div>

      {/* Scholarly Summary Header */}
      <div className="flex flex-wrap items-baseline justify-between gap-2 text-sm text-ink-muted print:text-[8.75pt]">
        <p>
          <span className="font-medium text-ink-primary">
            {publications.length} peer-reviewed publications
          </span>{" "}
          ({journalArticles.length} journal articles, {conferencePapers.length}{" "}
          selected conference papers, 2015–2025).
        </p>
        <span className="font-mono text-[11px] text-ink-muted">
          * denotes corresponding author
        </span>
      </div>

      {/* Filter & Search Controls */}
      <div className="no-print mt-5 space-y-4 border border-academic-border bg-surface-secondary/60 p-4 sm:p-5 print:hidden">
        {/* Row 1: Type Tabs + Keyword Search */}
        <div className="flex flex-col justify-between gap-3 md:flex-row md:items-center">
          <div
            role="tablist"
            aria-label="Filter publications by type"
            className="flex flex-wrap gap-1.5"
          >
            {typeTabs.map((tab) => {
              const selected = typeFilter === tab.value;
              return (
                <button
                  key={tab.value}
                  type="button"
                  role="tab"
                  aria-selected={selected}
                  onClick={() => setTypeFilter(tab.value)}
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

          <div className="relative w-full md:w-72">
            <label htmlFor="pub-search" className="sr-only">
              Search publications by title, author, venue, or year
            </label>
            <input
              id="pub-search"
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search title, author, venue, year..."
              className="w-full border border-academic-border bg-surface-primary py-1.5 pr-14 pl-3 text-xs text-ink-primary placeholder:text-ink-muted focus:border-academic-navy focus:outline-none"
            />
            {searchQuery.trim().length > 0 && (
              <button
                type="button"
                onClick={() => setSearchQuery("")}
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
              Theme:
            </span>
            {TOPIC_OPTIONS.map((topic) => {
              const selected = topicFilter === topic.value;
              return (
                <button
                  key={topic.value}
                  type="button"
                  onClick={() => setTopicFilter(topic.value)}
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

        {/* Active Result Count & Reset */}
        {hasActiveFilters && (
          <div
            aria-live="polite"
            className="flex flex-wrap items-center justify-between gap-2 border-t border-academic-border/80 pt-3 text-xs"
          >
            <p className="font-mono text-[11px] text-ink-muted">
              Showing{" "}
              <span className="font-semibold text-ink-primary">
                {totalMatches}
              </span>{" "}
              of {publications.length} publications
            </p>
            <button
              type="button"
              onClick={handleResetFilters}
              className="font-mono text-[11px] text-academic-navy underline-offset-2 hover:underline"
            >
              Reset all filters
            </button>
          </div>
        )}
      </div>

      {/* Empty State */}
      {totalMatches === 0 && (
        <div className="mt-6 border border-academic-border bg-surface-primary px-6 py-10 text-center">
          <p className="text-sm text-ink-muted">
            No publications match the current filter criteria.
          </p>
          <button
            type="button"
            onClick={handleResetFilters}
            className="mt-3 border border-academic-navy px-3.5 py-1.5 font-mono text-xs text-academic-navy transition-colors hover:bg-academic-navy hover:text-white"
          >
            Reset Filters
          </button>
        </div>
      )}

      {/* Peer-Reviewed Journal Articles */}
      {filteredJournals.length > 0 && (
        <div className="mt-8 print:mt-3.5">
          <div className="print-keep-with-next mb-2 flex items-baseline justify-between gap-2 print:mb-1">
            <h3 className="font-serif text-lg font-medium text-ink-primary">
              Peer-Reviewed Journal Articles
            </h3>
            <span className="font-mono text-xs text-ink-muted print:text-[8pt]">
              {filteredJournals.length} of {journalArticles.length}
            </span>
          </div>
          <ol className="divide-y divide-academic-border border-y border-academic-border">
            {filteredJournals.map((pub) => (
              <PublicationItem
                key={pub.id}
                pub={pub}
                code={`J${JOURNAL_INDEX_MAP.get(pub.id) ?? 0}`}
                isBibtexOpen={expandedIds.has(pub.id)}
                isCopied={copiedId === pub.id}
                onToggleBibtex={handleToggleBibtex}
                onCopyBibtex={handleCopyBibtex}
              />
            ))}
          </ol>
        </div>
      )}

      {/* Selected Peer-Reviewed Conference Papers */}
      {filteredConferences.length > 0 && (
        <div className="mt-10 print:mt-4">
          <div className="print-keep-with-next mb-2 flex items-baseline justify-between gap-2 print:mb-1">
            <h3 className="font-serif text-lg font-medium text-ink-primary">
              Selected Peer-Reviewed Conference Papers
            </h3>
            <span className="font-mono text-xs text-ink-muted print:text-[8pt]">
              {filteredConferences.length} of {conferencePapers.length}
            </span>
          </div>
          <ol className="divide-y divide-academic-border border-y border-academic-border">
            {filteredConferences.map((pub) => (
              <PublicationItem
                key={pub.id}
                pub={pub}
                code={`C${CONFERENCE_INDEX_MAP.get(pub.id) ?? 0}`}
                isBibtexOpen={expandedIds.has(pub.id)}
                isCopied={copiedId === pub.id}
                onToggleBibtex={handleToggleBibtex}
                onCopyBibtex={handleCopyBibtex}
              />
            ))}
          </ol>
        </div>
      )}
    </section>
  );
}
