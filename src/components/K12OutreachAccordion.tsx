"use client";

import { useState } from "react";
import { k12StemOutreach } from "@/data/teaching";

type OutreachTab = "ap-ib" | "workshops" | "contests";

export function K12OutreachAccordion() {
  const [isOpen, setIsOpen] = useState(false);
  const [activeTab, setActiveTab] = useState<OutreachTab>("ap-ib");

  return (
    <div
      className={`print-flow mt-10 border border-academic-border bg-surface-secondary/60 print:mt-4 print:bg-transparent ${
        !isOpen ? "print:hidden" : ""
      }`}
    >
      <button
        type="button"
        onClick={() => setIsOpen((prev) => !prev)}
        aria-expanded={isOpen}
        aria-controls="k12-outreach-panel"
        className="flex w-full items-center justify-between gap-4 px-5 py-4 text-left transition-colors hover:bg-surface-secondary"
      >
        <div>
          <p className="font-mono text-[11px] uppercase tracking-wider text-academic-navy">
            Secondary STEM &amp; Outreach Portfolio
          </p>
          <h4 className="mt-0.5 font-serif text-base font-medium text-ink-primary sm:text-lg">
            North American K-12 AP/IB STEM Tutoring, Math Contests &amp; Hands-on
            AI Workshops
          </h4>
        </div>
        <span className="no-print inline-flex shrink-0 items-center gap-1.5 border border-academic-border bg-surface-primary px-3 py-1 font-mono text-xs text-academic-navy print:hidden">
          {isOpen ? "Collapse" : "Expand"}
          <svg
            className={`h-3.5 w-3.5 transition-transform ${
              isOpen ? "rotate-180" : ""
            }`}
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            aria-hidden="true"
          >
            <path
              strokeLinecap="round"
              strokeLinejoin="round"
              d="M19 9l-7 7-7-7"
            />
          </svg>
        </span>
      </button>

      {isOpen && (
        <div
          id="k12-outreach-panel"
          className="border-t border-academic-border bg-surface-primary px-5 py-5"
        >
          {/* Sub-tabs */}
          <div
            role="tablist"
            aria-label="K-12 STEM outreach categories"
            className="no-print flex flex-wrap gap-2 border-b border-academic-border pb-3 print:hidden"
          >
            {(
              [
                { id: "ap-ib", label: "AP & IB DP Courses" },
                { id: "workshops", label: "Secondary AI & STEM Workshops" },
                { id: "contests", label: "AMC 8 & AMC 10 Preparation" },
              ] as const
            ).map((tab) => {
              const selected = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  role="tab"
                  aria-selected={selected}
                  onClick={() => setActiveTab(tab.id)}
                  className={`border px-3 py-1.5 text-xs font-medium transition-colors ${
                    selected
                      ? "border-academic-navy bg-academic-navy text-white"
                      : "border-academic-border bg-surface-secondary text-ink-muted hover:text-ink-primary"
                  }`}
                >
                  {tab.label}
                </button>
              );
            })}
          </div>

          {/* Tab Panel 1: AP & IB */}
          {activeTab === "ap-ib" && (
            <div className="mt-4 space-y-4">
              <p className="text-sm leading-relaxed text-ink-muted">
                {k12StemOutreach.apIbIntro}
              </p>

              <div className="overflow-x-auto border border-academic-border">
                <table className="w-full border-collapse text-left text-sm">
                  <thead>
                    <tr className="border-b border-academic-border bg-surface-secondary font-mono text-[11px] uppercase tracking-wider text-ink-muted">
                      <th className="px-4 py-2.5 font-medium">Subject</th>
                      <th className="px-4 py-2.5 font-medium">
                        Advanced Placement (AP)
                      </th>
                      <th className="px-4 py-2.5 font-medium">
                        IB Diploma Programme
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-academic-border">
                    {k12StemOutreach.apIbSubjects.map((row) => (
                      <tr key={row.subject} className="align-top">
                        <td className="whitespace-nowrap px-4 py-3 font-medium text-ink-primary">
                          {row.subject}
                        </td>
                        <td className="px-4 py-3 text-xs leading-6 text-ink-primary/90">
                          {row.advancedPlacement.map((course) => (
                            <div key={course}>{course}</div>
                          ))}
                        </td>
                        <td className="px-4 py-3 text-xs leading-6 text-ink-primary/90">
                          {row.ibDiploma.map((course) => (
                            <div key={course}>{course}</div>
                          ))}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="space-y-1.5 text-xs leading-relaxed text-ink-muted">
                <p>
                  <strong className="font-semibold text-ink-primary">
                    Additional AP computing courses:
                  </strong>{" "}
                  {k12StemOutreach.additionalApNote}
                </p>
                <p>
                  <strong className="font-semibold text-ink-primary">
                    Related IB topics:
                  </strong>{" "}
                  {k12StemOutreach.relatedIbNote}
                </p>
              </div>
            </div>
          )}

          {/* Tab Panel 2: Secondary AI & STEM Workshops */}
          {activeTab === "workshops" && (
            <div className="mt-4 space-y-4">
              <p className="text-sm leading-relaxed text-ink-muted">
                {k12StemOutreach.secondaryLecturesIntro}
              </p>
              <div className="space-y-3">
                {k12StemOutreach.workshops.map((workshop) => (
                  <article
                    key={workshop.id}
                    className="border border-academic-border bg-surface-secondary/50 p-4"
                  >
                    <h5 className="font-serif text-base font-medium text-ink-primary">
                      {workshop.title}
                    </h5>
                    <p className="mt-1.5 text-sm leading-relaxed text-ink-muted">
                      {workshop.description}
                    </p>
                  </article>
                ))}
              </div>
            </div>
          )}

          {/* Tab Panel 3: Math Contests */}
          {activeTab === "contests" && (
            <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-2">
              {k12StemOutreach.mathContests.map((contest) => (
                <article
                  key={contest.name}
                  className="border border-academic-border bg-surface-secondary/50 p-4"
                >
                  <h5 className="font-mono text-sm font-semibold text-academic-navy">
                    {contest.name}
                  </h5>
                  <p className="mt-1.5 text-sm leading-relaxed text-ink-muted">
                    {contest.description}
                  </p>
                </article>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
