import { serviceEntries, type ServiceCategory } from "@/data/service";

const CATEGORY_ORDER: ServiceCategory[] = [
  "Editorial Board",
  "National & Municipal Committees",
  "Conference Leadership",
  "University & Faculty Governance",
];

export function ServiceSection() {
  return (
    <section
      id="service"
      className="scroll-mt-20 border-b border-academic-border py-14"
    >
      <div className="print-keep-with-next mb-6 flex items-baseline justify-between gap-4 border-b border-academic-border pb-3 print:mb-3 print:pb-1.5">
        <h2 className="font-serif text-2xl font-medium text-ink-primary sm:text-[1.75rem]">
          Academic &amp; Professional Service
        </h2>
        <span className="font-mono text-xs text-ink-muted">05</span>
      </div>

      <div className="space-y-8 print:space-y-3.5">
        {CATEGORY_ORDER.map((category) => {
          const items = serviceEntries.filter((e) => e.category === category);
          if (items.length === 0) return null;
          return (
            <div key={category}>
              <h3 className="mb-2.5 font-mono text-xs font-semibold uppercase tracking-wider text-academic-navy print:mb-1 print:text-[8pt]">
                {category}
              </h3>
              <ul className="divide-y divide-academic-border border-y border-academic-border">
                {items.map((item) => (
                  <li
                    key={item.id}
                    className="flex flex-col justify-between gap-1 py-3 text-sm sm:flex-row sm:items-baseline print:flex-row print:items-baseline print:py-1.5 print:text-[8.75pt]"
                  >
                    <div>
                      <span className="font-medium text-ink-primary">
                        {item.role}
                      </span>
                      <span className="text-ink-muted">
                        , {item.organization}
                      </span>
                    </div>
                    <span className="shrink-0 font-mono text-xs text-academic-navy print:text-[8pt]">
                      {item.period}
                    </span>
                  </li>
                ))}
              </ul>
            </div>
          );
        })}
      </div>
    </section>
  );
}
