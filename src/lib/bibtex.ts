import type { Publication } from "@/data/publications";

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

function formatBibtexAuthor(author: string): string {
  const trimmed = author.trim();
  if (trimmed.toLowerCase() === "et al." || trimmed.toLowerCase() === "etc.") {
    return "others";
  }
  if (trimmed === "Junqi Guo") {
    return "Guo, Junqi";
  }
  const parts = trimmed.split(/\s+/);
  if (parts.length >= 2) {
    return `${parts[0]}, ${parts.slice(1).join(" ")}`;
  }
  return trimmed;
}

function escapeBibtexValue(value: string): string {
  return value.replace(/&/g, "\\&").replace(/–/g, "--").replace(/—/g, "---");
}

export function generateBibtexKey(pub: Publication): string {
  const firstAuthor = pub.authors[0] ?? "guo";
  const surname =
    firstAuthor === "Junqi Guo"
      ? "guo"
      : firstAuthor.split(/\s+/)[0].toLowerCase().replace(/[^a-z0-9]/g, "");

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
  const entryType = pub.type === "journal" ? "article" : "inproceedings";
  const key = generateBibtexKey(pub);
  const authors = pub.authors.map(formatBibtexAuthor).join(" and ");
  const title = escapeBibtexValue(pub.title);
  const venue = escapeBibtexValue(pub.venue);

  const fields: Array<[string, string]> = [
    ["author", `{${authors}}`],
    ["title", `{{${title}}}`],
    [pub.type === "journal" ? "journal" : "booktitle", `{${venue}}`],
    ["year", `{${pub.year}}`],
  ];

  if (pub.volume) {
    fields.push(["volume", `{${pub.volume}}`]);
  }
  if (pub.issue) {
    fields.push(["number", `{${escapeBibtexValue(pub.issue)}}`]);
  }
  if (pub.pages) {
    fields.push(["pages", `{${escapeBibtexValue(pub.pages)}}`]);
  }
  if (pub.doi) {
    fields.push(["doi", `{${pub.doi}}`]);
  }

  const body = fields
    .map(([field, val], idx) => {
      const comma = idx < fields.length - 1 ? "," : "";
      return `  ${field.padEnd(9)} = ${val}${comma}`;
    })
    .join("\n");

  return `@${entryType}{${key},\n${body}\n}`;
}
