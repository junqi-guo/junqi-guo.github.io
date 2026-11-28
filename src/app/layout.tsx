import type { Metadata } from "next";
import { Inter, JetBrains_Mono, Newsreader } from "next/font/google";
import { profile } from "@/data/profile";
import "./globals.css";

const newsreader = Newsreader({
  subsets: ["latin"],
  variable: "--font-newsreader",
  display: "swap",
});

const inter = Inter({
  subsets: ["latin"],
  variable: "--font-inter",
  display: "swap",
});

const jetbrainsMono = JetBrains_Mono({
  subsets: ["latin"],
  variable: "--font-jetbrains-mono",
  display: "swap",
});

const pageTitle = `${profile.displayName} — Professor of Artificial Intelligence & Academic Leader`;
const pageDescription =
  "Academic homepage and curriculum vitae of Junqi Guo, Ph.D., Professor of Artificial Intelligence, former Vice Dean of the Faculty of Artificial Intelligence at Beijing Normal University (2010–2025), and researcher in AI in Education (AIED), educational large language models, and wearable intelligent sensing. Based in the Ontario, Canada.";

export const metadata: Metadata = {
  title: pageTitle,
  description: pageDescription,
  authors: [{ name: profile.displayName }],
  creator: profile.displayName,
  keywords: [
    "Junqi Guo",
    "Professor of Artificial Intelligence",
    "Academic Leadership",
    "AI in Education",
    "AIED",
    "Educational Large Language Models",
    "MuduoLLM",
    "Multimodal Learning Analytics",
    "Wearable Intelligent Sensing",
    "Signal Processing",
    "Higher Education Curriculum Development",
    "Beijing Normal University",
  ],
  openGraph: {
    type: "profile",
    locale: "en_CA",
    title: pageTitle,
    description: pageDescription,
    siteName: profile.displayName,
  },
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
    <html
      lang="en"
      className={`${newsreader.variable} ${inter.variable} ${jetbrainsMono.variable}`}
    >
      <body className="min-h-screen bg-surface-primary text-ink-primary font-sans antialiased">
        {children}
      </body>
    </html>
  );
}
