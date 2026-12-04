import type { Metadata } from "next";
import { profile } from "@/data/profile";
import { professionalWebsite, researchGateProfile } from "@/data/career";
import "./globals.css";

const pageTitle = `${profile.displayName} | AI Research, Academic Leadership & STEM Education`;
const pageDescription =
  "Former Professor and Vice Dean at Beijing Normal University, with expertise in educational AI research, academic leadership, curriculum innovation, and STEM education.";
const sharingImage = {
  url: new URL("academic-portfolio.jpg", professionalWebsite),
  width: 1200,
  height: 630,
  alt: "Junqi Guo, Ph.D. • AI Researcher · Academic Leader · STEM Educator",
};

const person = {
  "@context": "https://schema.org",
  "@type": "Person",
  "@id": `${professionalWebsite}#junqi-guo`,
  name: profile.fullName,
  honorificSuffix: "Ph.D.",
  url: professionalWebsite,
  image: new URL(profile.avatarPath, professionalWebsite).href,
  description: `${profile.subtitle}. ${profile.formerRole}.`,
  alumniOf: profile.education.map(({ institution }) => ({ "@type": "CollegeOrUniversity", name: institution })),
  hasCredential: profile.education.map(({ degree }) => ({
    "@type": "EducationalOccupationalCredential",
    name: degree,
    credentialCategory: "degree",
  })),
  knowsAbout: ["Educational AI research", "Academic leadership and curriculum innovation", "AI and STEM education"],
  sameAs: [researchGateProfile],
};

export const metadata: Metadata = {
  title: pageTitle,
  description: pageDescription,
  authors: [{ name: profile.displayName }],
  creator: profile.displayName,
  metadataBase: new URL(professionalWebsite),
  alternates: { canonical: professionalWebsite },
  referrer: "no-referrer",
  openGraph: {
    type: "profile",
    locale: "en_CA",
    title: pageTitle,
    description: pageDescription,
    siteName: profile.displayName,
    url: professionalWebsite,
    images: [sharingImage],
  },
  twitter: { card: "summary_large_image", title: pageTitle, description: pageDescription, images: [sharingImage] },
  robots: {
    index: true,
    follow: true,
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en-CA">
      <head>
        <link rel="preload" href="/fonts/inter-latin.woff2" as="font" type="font/woff2" crossOrigin="anonymous" />
      </head>
      <body className="min-h-screen bg-surface-primary text-ink-primary font-sans antialiased">
        <script type="application/ld+json"
          dangerouslySetInnerHTML={{ __html: JSON.stringify(person).replace(/</g, "\\u003c") }} />
        {children}
      </body>
    </html>
  );
}
