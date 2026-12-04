export function PrivacyStatement() {
  return (
    <section
      id="privacy-responsible-use"
      tabIndex={-1}
      aria-labelledby="privacy-responsible-use-heading"
      className="no-print mt-5 scroll-mt-20 border-t border-academic-border pt-4"
    >
      <h3 id="privacy-responsible-use-heading" className="font-serif text-base font-medium text-ink-primary">
        Privacy &amp; Responsible Use
      </h3>
      <div className="mt-2 max-w-[74ch] space-y-2 text-sm leading-relaxed text-ink-muted">
        <p>
          This portfolio serves static pages and downloads. It has no contact form, portfolio analytics, advertising,
          embedded third-party applications, or site-managed cookies. Fonts are served with the site. Publication
          filters run in your browser, and copying BibTeX uses your browser’s clipboard.
        </p>
        <p>
          GitHub Pages hosts the site and may process request information to deliver and secure it. If you email me,
          your message and contact details are shared through your email provider. External sites operate under their
          own privacy practices.
        </p>
        <p>
          Mentorship summaries focus on academic outcomes. Please keep private learner information out of AI tools
          and check generated content against reliable sources. See{" "}
          <a href="#responsible-ai" className="underline">Responsible AI in Education</a> for the teaching principles.
        </p>
      </div>
    </section>
  );
}
