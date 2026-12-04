import { serviceEntries, type ServiceCategory } from "@/data/service";

const CATEGORY_ORDER: ServiceCategory[] = [
  "Editorial Board",
  "National & Municipal Committees",
  "Conference Leadership",
  "University & Faculty Governance",
];

export function ServiceSection() {
  return (
    <>
      <div className="space-y-8 print:space-y-3.5">
        {CATEGORY_ORDER.map((category) => {
          const items = serviceEntries.filter((e) => e.category === category);
          if (items.length === 0) return null;
          return (
            <div key={category}>
              <h3 className="mb-2.5 font-serif text-lg font-medium text-academic-navy print:mb-1 print:text-[8pt]">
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
                    <span className="self-start shrink-0 bg-surface-primary font-mono text-[13px] text-academic-navy print:text-[8pt]">
                      {item.period}
                    </span>
                  </li>
                ))}
              </ul>
            </div>
          );
        })}
      </div>
    </>
  );
}
