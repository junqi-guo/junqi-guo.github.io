import type { Publication } from "@/data/publications";
import { normalizePublicationDoi, publicationDoiUrl } from "@/lib/publicationCitation";

const STOP_WORDS = new Set([
  "a",
  "an",
  "the",
  "of",
  "for",
  "on",
  "in",
  "to",
  "by",
  "with",
  "using",
  "based",
  "and",
  "from",
]);

function escapeBibtexValue(value: string): string {
  return value.replace(/[\\{}&%$#_^~]/g, (char) => {
    if (char === "\\") return "\\textbackslash{}";
    if (char === "^") return "\\textasciicircum{}";
    if (char === "~") return "\\textasciitilde{}";
    return `\\${char}`;
  });
}

export function generateBibtexKey(pub: Publication): string {
  if (pub.citationKey) return pub.citationKey;
  const surname = pub.authors[0].split(",")[0]
    .normalize("NFD")
    .toLowerCase()
    .replace(/[^a-z0-9]/g, "");

  const titleWords = pub.title
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, " ")
    .split(/\s+/)
    .filter((w) => w.length > 0 && !STOP_WORDS.has(w));

  const keyword = titleWords[0] ?? "paper";
  const venueToken = (pub.venueShort ?? pub.venue)
    .toLowerCase()
    .replace(/[^a-z0-9]/g, "")
    .slice(0, 8);

  return `${surname}${pub.year}${keyword}_${venueToken}`;
}

export function generateBibtex(pub: Publication): string {
  const entryType = pub.citationType ?? (pub.type === "journal" ? "article" : "inproceedings");
  const key = generateBibtexKey(pub);
  const authors = pub.authors.map(escapeBibtexValue).join(" and ");
  const title = escapeBibtexValue(pub.title);
  const venue = escapeBibtexValue(pub.venue);

  const fields: Array<[string, string]> = [
    ["author", `{${authors}}`],
    ["title", `{{${title}}}`],
    [entryType === "article" ? "journal" : "booktitle", `{${venue}}`],
    ["year", `{${pub.year}}`],
  ];

  if (pub.volume) {
    fields.push(["volume", `{${pub.volume}}`]);
  }
  if (pub.issue) {
    fields.push(["number", `{${escapeBibtexValue(pub.issue)}}`]);
  }
  if (pub.pages) {
    fields.push(["pages", `{${escapeBibtexValue(pub.pages.replace(/\s*[-–—]+\s*/g, "--"))}}`]);
  }
  if (pub.articleNumber) {
    fields.push(["eid", `{${escapeBibtexValue(pub.articleNumber)}}`]);
  }
  if (entryType === "inproceedings" && pub.publisher) {
    fields.push(["publisher", `{${escapeBibtexValue(pub.publisher)}}`]);
  }
  const doi = normalizePublicationDoi(pub.doi);
  if (doi) {
    fields.push(["doi", `{${doi}}`]);
    fields.push(["url", `{${publicationDoiUrl(doi)}}`]);
  }

  const body = fields
    .map(([field, val], idx) => {
      const comma = idx < fields.length - 1 ? "," : "";
      return `  ${field.padEnd(9)} = ${val}${comma}`;
    })
    .join("\n");

  return `@${entryType}{${key},\n${body}\n}`;
}
