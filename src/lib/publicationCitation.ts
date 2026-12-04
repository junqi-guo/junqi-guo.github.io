import type { Publication } from "@/data/publications";

export function displayPublicationAuthor(author: string): string {
  const [family, given] = author.split(", ", 2);
  return given ? `${given} ${family}` : author;
}

export function normalizePublicationDoi(doi: Publication["doi"]): string | undefined {
  const identifier = doi?.trim().replace(/^(?:https?:\/\/(?:dx\.)?doi\.org\/|doi:\s*)+/i, "");
  if (!identifier || !/^10\.\d{4,9}\/\S+$/i.test(identifier)) {
    return undefined;
  }
  return identifier;
}

export function publicationDoiUrl(doi: Publication["doi"]): string | undefined {
  const identifier = normalizePublicationDoi(doi);
  if (!identifier) return undefined;
  const path = identifier.split("/").map(encodeURIComponent).join("/");
  return `https://doi.org/${path}`;
}
