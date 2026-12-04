import type { MetadataRoute } from "next";
import { professionalWebsite } from "@/data/career";

export const dynamic = "force-static";

export default function sitemap(): MetadataRoute.Sitemap {
  return [{ url: professionalWebsite }];
}
