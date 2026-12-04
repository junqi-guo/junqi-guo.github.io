import { publications, type Publication, type PublicationTopic, type PublicationType } from "../data/publications";
import { displayPublicationAuthor } from "./publicationCitation";

export type PublicationSort = "newest" | "oldest" | "title";
type QuartileFilter = NonNullable<Publication["jcrQuartile"]> | "JCR-Q4" | "unspecified";

export interface PublicationFilters {
  type: "all" | PublicationType;
  topic: "all" | PublicationTopic;
  indexing: string[];
  quartile: "all" | QuartileFilter;
  year: "all" | number;
  query: string;
}

export const defaultPublicationFilters: PublicationFilters = {
  type: "all",
  topic: "all",
  indexing: [],
  quartile: "all",
  year: "all",
  query: "",
};

const recordedIndexing = new Set(publications.flatMap(({ indexing }) => indexing));
export const publicationIndexOptions = ["SCI", "SCIE", "EI", "CCF-Recommended"].filter(
  (label) => recordedIndexing.has(label),
);
export const publicationQuartileOptions: QuartileFilter[] = [
  "JCR-Q1", "JCR-Q2", "JCR-Q3", "JCR-Q4", "unspecified",
];
export const publicationYears = [...new Set(publications.map(({ year }) => year))].sort((a, b) => b - a);

export function publicationMetricLabels(pub: Publication): string[] {
  const labels = [...pub.indexing];
  if (pub.jcrQuartile) labels.push(pub.jcrQuartile);
  if (pub.impactFactor !== undefined) labels.push(`IF: ${pub.impactFactor}`);
  return labels;
}

function searchable(value: string): string {
  return value
    .normalize("NFD")
    .replace(/\p{M}/gu, "")
    .toLowerCase()
    .replace(/\bif:\s*/g, "if ")
    .replace(/(?:\s*[-–—‐‑]\s*|\s+)/g, " ")
    .trim();
}

const searchTextById = new Map<string, string>();

function searchText(pub: Publication): string {
  const cached = searchTextById.get(pub.id);
  if (cached !== undefined) return cached;
  const text = searchable([
    pub.title,
    pub.authors.map(displayPublicationAuthor).join(" "),
    pub.authors.join(" "),
    pub.authors.map((author) => author.replace(", ", " ")).join(" "),
    pub.venue,
    pub.venueShort,
    pub.year,
    pub.onlinePublicationYear,
    pub.conferenceYear,
    pub.doi,
    pub.doi && `https://doi.org/${pub.doi}`,
    publicationMetricLabels(pub).join(" "),
    pub.topics.join(" "),
  ].join(" "));
  searchTextById.set(pub.id, text);
  return text;
}

export function findPublications(filters: PublicationFilters): Publication[] {
  const query = searchable(filters.query);
  return publications.filter((pub) =>
    (filters.type === "all" || pub.type === filters.type)
    && (filters.topic === "all" || pub.topics.includes(filters.topic))
    && (filters.indexing.length === 0 || filters.indexing.some((index) => pub.indexing.includes(index)))
    && (filters.quartile === "all" || (pub.jcrQuartile ?? "unspecified") === filters.quartile)
    && (filters.year === "all" || pub.year === filters.year)
    && (!query || searchText(pub).includes(query))
  );
}

const titleOrder = new Intl.Collator("en-CA", { sensitivity: "base" });

export function sortPublications(records: Publication[], sort: PublicationSort): Publication[] {
  return [...records].sort((a, b) => {
    if (sort === "title") return titleOrder.compare(a.title, b.title);
    return sort === "oldest" ? a.year - b.year : b.year - a.year;
  });
}
