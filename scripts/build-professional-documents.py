"""Render the public professional PDFs from the website's academic records."""

import argparse
import json
import os
import subprocess
from html import escape
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import KeepTogether, PageBreak, Paragraph, SimpleDocTemplate


ROOT = Path(__file__).resolve().parent.parent
NAVY = colors.HexColor("#1E3A5F")
INK = colors.HexColor("#182333")
MUTED = colors.HexColor("#46576B")
RULE = colors.HexColor("#CBD5E1")
MARGIN = 50
DASHES = str.maketrans({"–": "-", "—": "-", "‑": "-"})


def load_records():
    return json.loads(subprocess.check_output(
        ["node", str(ROOT / "scripts" / "professional-document-data.mjs")],
        cwd=ROOT, encoding="utf-8",
    ))


def add_fonts(directory):
    for name, filename in (("Arial", "arial.ttf"), ("Arial-Bold", "arialbd.ttf"), ("Arial-Italic", "ariali.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(directory / filename)))
    pdfmetrics.registerFontFamily(
        "Arial", normal="Arial", bold="Arial-Bold", italic="Arial-Italic", boldItalic="Arial-Bold",
    )


def text(value):
    return escape(str(value).translate(DASHES), quote=False)


def link(label, url):
    return f'<a href="{escape(url, quote=True)}" color="#1E3A5F"><u>{text(label)}</u></a>'


class ProfessionalDocument:
    def __init__(self, data, title, resume=False):
        self.data = data
        self.identity = data["identity"]
        self.title = title
        self.story = []
        body_size, leading = (11, 15.1) if resume else (10.25, 14)
        self.styles = {}
        definitions = {
            "name": dict(fontName="Arial-Bold", fontSize=28, leading=33, textColor=NAVY, spaceAfter=5),
            "subtitle": dict(fontName="Arial-Bold", fontSize=12, leading=16, spaceAfter=3),
            "contact": dict(fontSize=10.4, leading=15.2, textColor=MUTED, spaceAfter=5),
            "heading": dict(fontName="Arial-Bold", fontSize=14, leading=18, textColor=NAVY,
                            spaceBefore=9 if resume else 11, spaceAfter=6, keepWithNext=True),
            "subheading": dict(fontName="Arial-Bold", fontSize=11, leading=14, textColor=NAVY,
                               spaceBefore=6, spaceAfter=3, keepWithNext=True),
            "body": dict(spaceAfter=6),
            "entry": dict(spaceAfter=2 if resume else 4),
            "compact": dict(fontSize=9.8, leading=12.5, spaceAfter=5),
            "citation": dict(fontSize=9.8, leading=12.8, leftIndent=26, firstLineIndent=-26, spaceAfter=7),
        }
        base = ParagraphStyle("base", fontName="Arial", fontSize=body_size, leading=leading,
                              textColor=INK, allowWidows=0, allowOrphans=0)
        for name, options in definitions.items():
            self.styles[name] = ParagraphStyle(name, parent=base, **options)

    def paragraph(self, content, style="body"):
        return Paragraph(content, self.styles[style])

    def plain(self, content, style="body"):
        self.story.append(self.paragraph(text(content), style))

    def heading(self, title):
        self.plain(title, "heading")

    def subheading(self, title):
        self.plain(title, "subheading")

    def record(self, label, detail, style="entry", inline=False):
        separator = "  ·  " if inline else "<br/>"
        self.story.append(KeepTogether([
            self.paragraph(f"<b>{text(label)}</b>{separator}{text(detail)}", style),
        ]))

    def bullet(self, content, source=None):
        style = self.styles["body"]
        bullet = ParagraphStyle("bullet", parent=style, leftIndent=12, bulletIndent=0, bulletFontName="Arial")
        markup = text(content)
        if source:
            markup += " " + link(*source) + "."
        self.story.append(Paragraph(markup, bullet, bulletText="•"))

    def header(self):
        self.plain(self.identity["name"], "name")
        self.plain(self.identity["subtitle"], "subtitle")
        self.plain(self.identity["formerRole"], "contact")
        fields = [
            text(self.identity["location"]),
            link(self.identity["email"], "mailto:" + self.identity["email"]),
            link(self.identity["website"].removeprefix("https://").rstrip("/"), self.identity["website"]),
        ]
        self.story.append(self.paragraph("  ·  ".join(fields), "contact"))
        self.story.append(self.paragraph("  ·  ".join(
            link(profile["label"], profile["url"]) for profile in self.identity["profiles"]
        ), "contact"))

    def education(self):
        self.heading("Education")
        for item in self.data["education"]:
            self.record(item["degree"], f'{item["institution"]}  ·  {item["period"]}')

    def page(self):
        self.story.append(PageBreak())

    def footer(self, canvas, doc):
        width, _ = letter
        canvas.setStrokeColor(RULE)
        canvas.setLineWidth(0.55)
        canvas.line(MARGIN, 38, width - MARGIN, 38)
        canvas.setFillColor(MUTED)
        canvas.setFont("Arial", 9)
        canvas.drawString(MARGIN, 25, f'{self.identity["name"]}  ·  {self.title}')
        canvas.drawRightString(width - MARGIN, 25, f"Page {doc.page}")

    def write(self, output):
        footer = self.footer

        class NumberedDocument(SimpleDocTemplate):
            def afterPage(self):
                footer(self.canv, self)

        document = NumberedDocument(
            str(output), pagesize=letter, leftMargin=MARGIN, rightMargin=MARGIN,
            topMargin=43, bottomMargin=53, title=self.title + " | " + self.identity["name"],
            author=self.identity["name"], subject="Academic and professional record",
            creator="Junqi Guo Academic Portfolio",
        )

        def stable_canvas(*args, **kwargs):
            kwargs["invariant"] = True
            kwargs["initialFontName"] = "Arial"
            return Canvas(*args, **kwargs)

        document.build(self.story, canvasmaker=stable_canvas)


def write_cv(data, output):
    cv = ProfessionalDocument(data, "Academic Curriculum Vitae")
    cv.header()
    cv.heading("Academic Profile")
    tenure = data["appointmentYears"]
    n_journal, n_conference = len(data["journal"]), len(data["conference"])
    cv.plain(
        f'{tenure["years"]} years of university teaching and research at {tenure["institution"]} '
        f'({tenure["period"]}). My academic work combines educational AI, undergraduate program development, '
        "curriculum design, and university teaching in computer science and electrical engineering."
    )
    for index, focus in enumerate(data["focus"]):
        suffix = " (current development focus)" if index == 3 else ""
        cv.bullet(focus + suffix)
    cv.education()
    cv.heading("Academic Appointments")
    for appointment in data["appointments"]:
        cv.record(f'{appointment["title"]}  ·  {appointment["period"]}',
                  f'{appointment["department"]}, {appointment["institution"]}')
    cv.heading("Research Interests & Expertise")
    cv.subheading("Established Research Expertise")
    cv.plain("Educational AI and classroom assessment, wearable sensing and physiological signal analysis, "
             "and image processing and retrieval. The publication record also covers signal processing and communications.")
    cv.subheading("Current Research Interests")
    interests = data["researchInterests"]
    cv.plain(", ".join(interests[:-1]) + ", and " + interests[-1] + ".")

    cv.page()
    cv.heading("Funded Research Projects")
    grants = data["fundedGrants"]
    cv.plain(f'{len(grants)} projects, including {data["piCount"]} as principal investigator. '
             "Amounts refer to documented project funding.")
    for role, label in (("Principal Investigator", "Principal Investigator"),
                        ("Core Participant", "Key Research Team Member")):
        cv.subheading(label)
        for grant in grants:
            if grant["role"] == role:
                identifier = f' · Grant {grant["identifier"]}' if grant.get("identifier") else ""
                cv.record(grant["project"], f'{grant["source"]}  ·  {grant["period"]}  ·  {grant["funding"]}{identifier}',
                          "compact")
    cv.heading("Selected Research Contributions & Impact")
    case = data["classroomCase"]
    cv.plain(case["title"], "subheading")
    cv.story.append(cv.paragraph(
        text(case["highlights"][0] + " The team integrated computer vision, natural language processing and statistical "
             "modelling for classroom assessment. Beijing Normal University deployed the platform in Smart Classroom 102.")
        + " " + link("Beijing Normal University announcement", case["announcementUrl"]) + "."
    ))
    research_summaries = {
        "contrib-muduollm": "Contributed to curriculum-aligned language model research and development within the BNU faculty.",
        "contrib-wearable-sensing": "Developed wearable sensing approaches for physiological signal analysis, fitness assessment and health monitoring.",
        "contrib-edu-info-processing": "Developed models for learning data analysis, educational resource protection and classroom teaching assessment.",
        "contrib-image-processing": "Studied image retrieval, object recognition and preprocessing for medical and educational applications.",
    }
    for contribution in data["researchContributions"]:
        cv.record(contribution["title"], research_summaries[contribution["id"]], "compact")

    cv.page()
    cv.heading("Academic Leadership & Administration")
    for role in data["leadershipRoles"]:
        cv.record(f'{role["role"]}  ·  {role["period"]}',
                  ", ".join(part for part in (role.get("unit"), role["organization"]) if part))
        if role["id"] == "vice-dean-fai":
            campus_text = ". ".join(
                f'{campus["campus"]} offered ' + " and ".join(campus["programs"]) for campus in data["campuses"]
            )
            cv.bullet(f'Led the proposal, approval and launch of {data["programCount"]} campus-specific offerings '
                      f'across two fields and two campuses. {campus_text}.')
            cv.bullet("Oversaw three existing undergraduate programs, supported periodic teaching evaluation by the "
                      "Ministry of Education, and led successful National and Beijing Municipal First-Class "
                      "Undergraduate Program designation applications for Computer Science and Technology and AI, respectively.")
            cv.bullet("Led the 2023 cross-campus curriculum revision. The approved framework comprised six modules "
                      "and about 180 specialized courses. Led the 2023 university-wide computing curriculum revision, "
                      "with seven core courses assigned to the Faculty of Artificial Intelligence.")
            cv.bullet("Established industry partnerships and teaching labs. During 2022-2024 the Faculty received "
                      "Beijing municipal teaching-resource awards and secured approval for one municipal platform "
                      "and two Ministry of Education industry-university education projects.")
            cv.bullet("Established partnerships with Dolphin BigData, UnionTech Software, Baidu and Huawei, and "
                      "supported the Innovation Design Laboratory and Robotics Laboratory.")
        elif role["id"] == "head-dept-electronics":
            cv.bullet("Coordinated course planning, teaching assignments and instructional resources. Led curriculum "
                      "alignment and supported laboratory learning and preparation for undergraduate program reviews.")
        elif role["id"] == "director-international-affairs":
            cv.bullet("Organized student programs with Cardiff University, the University of California, Berkeley, "
                      "and the University of Ljubljana. Supported faculty exchanges and partnerships including Dublin "
                      "City University, and established initiatives with the Manitoba Technology Accelerator.")
        else:
            cv.bullet("Led outreach in Henan and Anhui through secondary school liaisons, information sessions and family "
                      "consultations. Helped improve recruitment outcomes in 2022-2024, including the recorded 2023 high "
                      "in admissions preference rates.")

    cv.page()
    cv.heading("Teaching Experience & Subject Expertise")
    cv.plain(f'Taught {len(data["courses"])} university courses. Annual workload averaged more than {data["teachingPeriods"]} '
             "university teaching periods. The reporting period remains to be confirmed.")
    cv.plain("Computer science teaching included AI, algorithms and Python. Electrical engineering teaching included "
             "signals and systems, digital signal and image processing, and communications. Interdisciplinary foundations "
             "included probability, stochastic processes, Fourier analysis, measurement and engineering practice.")
    for level in ("undergraduate", "graduate"):
        cv.subheading(level.title() + " Courses Taught")
        for course in data["courses"]:
            if course["level"] == level:
                cv.story.append(cv.paragraph(f'<b>{text(course["title"])}</b>  ·  {text(course["years"])}', "compact"))
    cv.heading("Student Supervision & Mentorship")
    mentoring = data["mentoring"]
    cv.plain(f'Supervised {mentoring["graduateCount"]} documented full-time master\'s students. '
             f'{mentoring["graduateThesesRecognized"]} of the listed theses received college-level recognition. '
             f'The undergraduate record includes {mentoring["undergraduateThesesRecognized"]} award-winning theses '
             "in AI, sensing, educational technology and related computing fields.")
    cv.plain(" ".join(mentoring["classAdvisingNotes"]))

    cv.page()
    cv.heading("Teaching & Mentorship Awards")
    for level in dict.fromkeys(award["level"] for award in data["awards"]):
        cv.subheading(level.replace(" Award", " Awards"))
        for award in data["awards"]:
            if award["level"] == level:
                details = "  ·  ".join(part for part in (award["years"], award["role"], award.get("issuer")) if part)
                cv.record(award["title"], details, "compact", inline=True)
    cv.heading("Educational Innovation & Technology Projects")
    for project in data["teachingReformProjects"]:
        cv.record(project["project"],
                  f'{project["role"]}  ·  {project["period"]}  ·  {project["levelSource"]}  ·  {project["funding"]}',
                  "compact")
    game = data["releasedEducationProject"]
    metrics = {entry["label"]: entry["value"] for entry in game["metrics"]}
    cv.heading("Educational Software")
    cv.story.append(cv.paragraph(
        link(game["name"], game["demoUrl"]) + " · " + text(game["status"] + " · " + game["creatorCredit"]) + "."
    ))
    cv.plain(f'A bilingual mathematics game for {game["audience"]}, with {metrics["practice questions"]} questions '
             f'mapped to {metrics["knowledge points with questions"]} knowledge points. The Vite frontend uses SVG '
             "mathematics interactions and a serverless backend for question delivery and answer evaluation.")
    cv.plain(f'Current development interest includes interactive AI education. AI Explorer is {data["aiExplorerStatus"].lower()}.')

    cv.page()
    cv.heading("Academic & Professional Service")
    for entry in data["serviceEntries"]:
        period = "Documented in 2019 (end date unconfirmed)" if entry["period"] == "2019–Present" else entry["period"]
        cv.record(entry["role"], f'{entry["organization"]}  ·  {period}', "compact")

    cv.heading("Academic Publications")
    cv.story.append(cv.paragraph(
        text(f'{n_journal + n_conference} publications · {n_journal} journal articles · {n_conference} conference papers. ')
        + link("Publication archive", data["identity"]["website"] + "#publications") + "."
    ))
    cv.plain("Metrics and indexing labels are historical values from the original publication records. "
             "Independent verification is pending. Impact factors and JCR quartiles can vary by year and subject category.")
    cv.plain("* Verified corresponding author. † Original corresponding author designation pending verification.")
    for name, records in (("Journal Articles", data["journal"]), ("Conference Papers", data["conference"])):
        cv.subheading(f"{name} ({len(records)})")
        for publication in records:
            citation(cv, publication)
    cv.write(output)


def citation(doc, publication):
    authors = []
    for author in publication["authors"]:
        if author == "Junqi Guo":
            marker = ""
            if publication.get("correspondingAuthor"):
                marker = "*" if publication.get("correspondenceVerified") else "†"
            authors.append(f"<b>{text(author)}{marker}</b>")
        else:
            authors.append(text(author))
    details = [f'<i>{text(publication["venue"])}</i>', str(publication["year"])]
    if publication.get("volume"):
        issue = f'({publication["issue"]})' if publication.get("issue") else ""
        details.append(text(publication["volume"] + issue))
    if publication.get("pages"):
        details.append("pp. " + text(publication["pages"]))
    if publication.get("articleNumber"):
        details.append("Article " + text(publication["articleNumber"]))
    additional = []
    if publication.get("onlinePublicationYear"):
        additional.append(f'Online {publication["onlinePublicationYear"]}.')
    if publication.get("conferenceYear"):
        additional.append(f'Conference {publication["conferenceYear"]}.')
    if publication.get("doiUrl"):
        additional.append(link("DOI " + publication["doi"], publication["doiUrl"]))
    if publication["metrics"]:
        additional.append(text(" · ".join(publication["metrics"])))
    markup = (
        f'<b>[{publication["code"]}]</b> ' + ", ".join(authors)
        + f'. <b>{text(publication["title"])}</b><br/>' + ", ".join(details)
        + "." + (" " + " ".join(additional) if additional else "")
    )
    doc.story.append(KeepTogether([doc.paragraph(markup, "citation")]))


def write_resume(data, output):
    resume = ProfessionalDocument(data, "Professional Resume", resume=True)
    resume.header()
    resume.heading("Professional Summary")
    tenure = data["appointmentYears"]
    resume.plain(f'{tenure["years"]} years of university teaching and research at Beijing Normal University, combining '
                 "educational AI research, academic program development, curriculum design and engineering instruction.")

    resume.heading("Core Competencies")
    competencies = [
        "Classroom assessment, research design, and multimodal learning analytics.",
        "Program establishment, cross-campus curriculum renewal, and teaching evaluation.",
        "University CS and EE instruction, mentorship, and curriculum design.",
        "Current focus on AI-assisted prototyping for interactive education.",
    ]
    for focus, summary in zip(data["focus"], competencies):
        resume.story.append(resume.paragraph(f"<b>{text(focus)}</b> · {text(summary)}", "entry"))

    resume.heading("Professional Experience")
    resume.subheading(f'{tenure["institution"]}  ·  {tenure["period"]}')
    for appointment in data["appointments"]:
        resume.plain(f'{appointment["title"]}, {appointment["department"]}  ·  {appointment["period"]}', "entry")
    for role in data["leadershipRoles"]:
        resume.plain(f'{role["role"]}  ·  {role["period"]}', "entry")

    resume.heading("Selected Research & Leadership Achievements")
    count = len(data["journal"]) + len(data["conference"])
    resume.bullet(f'Published {count} academic papers and served as principal investigator on {data["piCount"]} '
                  "funded projects in educational AI, wearable sensing and other applied research areas.")
    resume.bullet(data["classroomCase"]["highlights"][0],
                  ("University announcement", data["classroomCase"]["announcementUrl"]))
    resume.bullet(f'Led the establishment of {data["programCount"]} undergraduate offerings across two fields and two '
                  "campuses. Led the 2023 curriculum revision and supported periodic undergraduate teaching evaluation.")

    resume.page()
    resume.heading("Teaching & Educational Expertise")
    resume.bullet(f'Taught {len(data["courses"])} undergraduate and graduate courses spanning computer science and electrical '
                  "engineering, including Introduction to Artificial Intelligence, Python programming, digital signal "
                  "and image processing, and communications.")
    resume.bullet(f'Averaged more than {data["teachingPeriods"]} university teaching periods annually '
                  f'(reporting period to be confirmed). The record includes {len(data["awards"])} teaching and mentorship '
                  "recognitions, including teaching achievements and awards for thesis supervision and project advising.")
    resume.bullet(f'Supervised {data["mentoring"]["graduateCount"]} documented master\'s students and advised undergraduate '
                  "theses and capstones in AI, wearable sensing, computer vision, and educational technology.")
    resume.bullet("Led funded curriculum innovation, including comprehensive reform of a computer science program "
                  "and development of an AI practice course using a robotics platform.")

    resume.heading("AI & STEM Curriculum Focus")
    resume.plain("Current curriculum and workshop design interests include AI literacy, programming and AI-assisted "
                 "development, mathematics enrichment, and AP and IB STEM subjects. Proposed learning activities connect "
                 "visual explanations, coding and hands-on problem-solving.")

    resume.heading("Technical Expertise")
    resume.plain("Machine learning, computer vision, natural language processing, multimodal analysis, statistical modelling, "
                 "and signal processing. Scientific computing and programming in Python, C++, MATLAB and C.")

    resume.heading("Educational Innovation & Technology")
    resume.plain("Contributed to MuduoLLM research and development with the Faculty of Artificial Intelligence at "
                 f'Beijing Normal University. AI Explorer, an interactive AI education platform, is {data["aiExplorerStatus"].lower()}.')
    game = data["releasedEducationProject"]
    resume.story.append(resume.paragraph(
        link(game["name"], game["demoUrl"]) + " · " + text(game["status"] + " · " + game["creatorCredit"]) + ". "
        + text(f'Bilingual {game["audience"]} mathematics practice, interactive SVG and serverless answer evaluation.')
    ))

    resume.education()
    resume.heading("Selected Academic Contributions")
    by_id = {item["id"]: item for item in data["journal"] + data["conference"]}
    for identifier in ("j-2021-guo-sensors", "j-2020-guo-spe-cognitive"):
        if identifier in data["selectedIds"]:
            item = by_id[identifier]
            resume.story.append(resume.paragraph(
                link(item["title"], item["doiUrl"]) + f' ({item["year"]}).', "entry"
            ))
    resume.write(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font-dir", type=Path,
                        default=Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "public")
    args = parser.parse_args()
    data = load_records()
    add_fonts(args.font_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for writer, filename in ((write_cv, data["identity"]["cvFilename"]),
                             (write_resume, data["identity"]["resumeFilename"])):
        writer(data, args.output_dir / filename)
        print(filename)


if __name__ == "__main__":
    main()
