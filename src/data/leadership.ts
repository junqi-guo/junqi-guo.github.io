import { bnuCollegeName, bnuTeachingAndResearch } from "./profile";

export type LeadershipCategory =
  | "academic-administration"
  | "international-partnerships"
  | "admissions-outreach";

export interface LeadershipPillar {
  id: string;
  anchor?: string;
  title: string;
  items: string[];
}

export interface LeadershipRole {
  id: string;
  role: string;
  unit?: string;
  organization: string;
  period: string;
  category: LeadershipCategory;
  pillars?: LeadershipPillar[];
  responsibilities?: string[];
}

export const viceDeanAppointment = {
  id: "vice-dean-fai",
  role: "Vice Dean",
  faculty: "Faculty of Artificial Intelligence",
  organization: bnuTeachingAndResearch.institution,
  period: "2019–2024",
};

const campusProgramEstablishments = [
  { campus: "Beijing Campus", programs: ["Artificial Intelligence"] },
  { campus: "Zhuhai Campus", programs: ["Artificial Intelligence", "Data Science and Big Data Technology"] },
];

export const undergraduateProgramEstablishments = {
  detailId: "undergraduate-program-establishments",
  campuses: campusProgramEstablishments,
  count: campusProgramEstablishments.flatMap(({ programs }) => programs).length,
  scope: "Across two campuses and two academic fields.",
};

export const leadershipRoles: LeadershipRole[] = [
  {
    id: viceDeanAppointment.id,
    role: `${viceDeanAppointment.role}, ${viceDeanAppointment.faculty}`,
    organization: viceDeanAppointment.organization,
    period: viceDeanAppointment.period,
    category: "academic-administration",
    pillars: [
      {
        id: "program-founding-accreditation",
        anchor: undergraduateProgramEstablishments.detailId,
        title: "Program Establishment & Quality Assurance",
        items: [
          "Oversaw day-to-day teaching administration for three existing undergraduate programs: Computer Science and Technology, Electronic Information Science and Technology, and Computer Science Teacher Education.",
          `Led the proposal, approval, and launch of ${undergraduateProgramEstablishments.count} undergraduate offerings at Beijing Normal University. Played a leading role in designing their initial curricula.`,
          "Led program development within the Faculty of Artificial Intelligence and supported the programs through a periodic undergraduate teaching evaluation by China's Ministry of Education. The programs passed the evaluation.",
          "Led successful applications for National First-Class Undergraduate Program designation in Computer Science and Technology and Beijing Municipal First-Class Undergraduate Program designation in Artificial Intelligence.",
        ],
      },
      {
        id: "curriculum-architecture",
        anchor: "curriculum-development",
        title: "Curriculum Design and Development",
        items: [
          'Led the 2023 curriculum revision for Artificial Intelligence, Computer Science and Technology, and Data Science and Big Data Technology across the Beijing and Zhuhai campuses. The revision emphasized "strong foundations, increased academic rigor, and practice-oriented learning." Following academic review and consultation, established a framework with six major modules and about 180 specialized courses.',
          "Led the development of a university-wide information literacy curriculum. Coordinated resources across faculties and consulted associate deans for teaching from multiple schools and departments about the needs of their disciplines. Led the development and official release of the revised university-wide computing curriculum framework in 2023. The Faculty of Artificial Intelligence was responsible for seven core courses in that framework.",
        ],
      },
      {
        id: "industry-university-partnerships",
        title: "Industry Partnerships and Teaching Resources",
        items: [
          "Brought industry resources into hands-on instruction and professional training. Established partnerships with Dolphin BigData, UnionTech Software, Baidu, and Huawei. Organized training in data engineering, desktop operating system development, AI, OpenHarmony, large language model applications, and preparation for CSP programming certification.",
          "Established and supported teaching labs, including the Innovation Design Laboratory and Robotics Laboratory, so undergraduates could work on projects across disciplines.",
          "Prioritized the development of teaching plans, instructional courseware, and other teaching resources. Led the establishment of provincial-level education platforms linking industry and universities. From 2022 to 2024, the Faculty received Beijing municipal awards for undergraduate teaching plans and materials. It also received approval for one Beijing municipal platform linking industry, universities, and research organizations and two Ministry of Education industry–university education projects.",
          "Contributed to work recognized by major teaching achievement awards, development of national first-class undergraduate courses, improvements in course and thesis management, undergraduate admissions outreach, and the development of professional internships.",
        ],
      },
    ],
  },
  {
    id: "head-dept-electronics",
    role: "Head, Department of Electronics",
    unit: bnuCollegeName,
    organization: "Beijing Normal University",
    period: "2015–2019",
    category: "academic-administration",
    responsibilities: [
      "Coordinated undergraduate course scheduling, faculty teaching assignments, and academic resource planning for the Department of Electronics.",
      "Led efforts to improve undergraduate teaching, align curricula, and assess student learning outcomes.",
      "Organized departmental teaching meetings, faculty mentoring, and collaboration across disciplines.",
      "Supported academic advising, undergraduate research participation, and career development in the department.",
      "Promoted hands-on and project-based learning by developing labs, working with industry partners, and incorporating internships.",
      "Took part in faculty recruitment, teaching evaluations, and professional development for junior faculty members.",
      "Coordinated the department's preparation for undergraduate program reviews, academic inspections, and university quality assurance processes.",
    ],
  },
  {
    id: "director-international-affairs",
    role: "Director of International Affairs",
    unit: "Faculty of Artificial Intelligence",
    organization: "Beijing Normal University",
    period: "2019–2021",
    category: "international-partnerships",
    responsibilities: [
      "Led undergraduate exchange and partnership initiatives for the Faculty of Artificial Intelligence, creating opportunities for students to study abroad and for faculty to collaborate internationally.",
      "Organized summer and short-term study programs with partners including Cardiff University (United Kingdom), the University of California, Berkeley (United States), and the University of Ljubljana (Slovenia). Selected students received funding support from the Faculty.",
      "Supported faculty exchanges and other academic activities with universities and research institutions abroad, including international summer schools, academic visits, and joint educational events.",
      "Helped establish venues for international collaboration and partnerships for student development with universities including Cardiff University and Dublin City University (Ireland), supporting the Faculty's international engagement strategy.",
      "Established joint initiatives with the Manitoba Technology Accelerator (Canada) to offer North American entrepreneurship guidance and international startup mentorship to graduating students interested in innovation and technology commercialization.",
    ],
  },
  {
    id: "admissions-outreach-leader",
    role: "Group Leader for Undergraduate Admissions Outreach",
    unit: "Henan and Anhui Provinces",
    organization: "Beijing Normal University",
    period: "2019–2024",
    category: "admissions-outreach",
    responsibilities: [
      "Led undergraduate admissions outreach and recruitment for Beijing Normal University in Henan and Anhui provinces from 2019 to 2024, coordinating a network of high school liaisons, admissions ambassadors, academic advisors, and student outreach representatives.",
      "Expanded the recruitment network across both provinces, adding several secondary schools as recruitment sites and strengthening long-standing relationships with schools.",
      "Expanded outreach through social media groups, livestreamed information sessions, education media, and in-person consultations, increasing engagement with students and families.",
      "Organized large annual admissions outreach events during the national college entrance examination period, with livestreamed seminars, in-person information sessions, and telephone consultations for prospective students and families.",
      "Organized on-campus information sessions and other recruitment activities to introduce students across disciplines to available majors and raise program visibility.",
      "From 2022 to 2024, helped improve recruitment results and first-choice application rates for Artificial Intelligence and computer science-related programs. Admissions preference rates reached a record high in 2023.",
      "Coordinated and supported international undergraduate recruitment for the Faculty of Artificial Intelligence through admissions outreach, program information, and communication with prospective applicants.",
      "Received multiple university-level awards for undergraduate admissions outreach and recruitment.",
    ],
  },
];
