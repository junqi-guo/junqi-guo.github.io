export type LeadershipCategory =
  | "academic-administration"
  | "international-partnerships"
  | "admissions-outreach";

export interface LeadershipPillar {
  id: string;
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

export const leadershipRoles: LeadershipRole[] = [
  {
    id: "vice-dean-fai",
    role: "Vice Dean, Faculty of Artificial Intelligence",
    organization: "Beijing Normal University",
    period: "2019–2024",
    category: "academic-administration",
    pillars: [
      {
        id: "program-founding-accreditation",
        title: "Program Founding & Accreditation",
        items: [
          "Oversaw daily teaching administration of the three existing Undergraduate Programs, including Computer Science and Technology, Electronic Information Science and Technology, and Computer Science Teacher Education.",
          "Led the successful approval and establishment of three new Undergraduate Programs, including the Artificial Intelligence Program at Beijing Normal University, the Artificial Intelligence Program, and the Data Science and Big Data Technology Program at Zhuhai Campus of Beijing Normal University, and played a leading role in their early-stage curriculum construction.",
          "Led the development and academic construction of all the above undergraduate programs within the Faculty of Artificial Intelligence, and successfully supported these programs in passing the periodic undergraduate education and teaching evaluation conducted by the Ministry of Education of China.",
          "Led the successful application for the National First-Class Undergraduate Program designation in Computer Science and Technology, as well as the Beijing Municipal First-Class Undergraduate Program designation in Artificial Intelligence.",
        ],
      },
      {
        id: "curriculum-architecture",
        title: "Curriculum Architecture",
        items: [
          'Led the 2023 comprehensive revision and curriculum redevelopment of undergraduate programs for the Artificial Intelligence, Computer Science and Technology, and Data Science and Big Data Technology across the Beijing and Zhuhai campuses of Beijing Normal University. The revised programs emphasized the educational principles of "strong foundations, increased academic rigor, and practice-oriented learning." Through a rigorous academic review and consultation process, established a structured curriculum framework consisting of six major modules and approximately 180 specialized course offerings.',
          "Led the development of a university-wide information literacy public curriculum system at Beijing Normal University. Coordinated cross-faculty academic resources and organized consultation meetings with associate deans for teaching from multiple schools and departments to assess disciplinary needs for information literacy education. Led the formulation and official release of the 2023 revised university-wide computer public curriculum training framework, with the Faculty of Artificial Intelligence responsible for seven core public courses.",
        ],
      },
      {
        id: "industry-university-partnerships",
        title: "Industry-University Partnerships & Instructional Infrastructure",
        items: [
          "Led practical teaching enhancement and instructional resource development initiatives by introducing external industry resources and strengthening professional training programs. Established partnerships with leading technology enterprises including Dolphin BigData, UnionTech Software, Baidu, and Huawei, and organized professional training programs covering data engineering, desktop operating system development, AI, OpenHarmony, large language model applications, and CSP programming certification training.",
          "Established and supported specialized teaching and innovation laboratory spaces, including the Innovation Design Laboratory and Robotics Laboratory, to enhance interdisciplinary innovation training for undergraduate students.",
          "Emphasized the development of high-quality teaching resources, instructional courseware, and teaching plans, and led the establishment of provincial-level industry-university collaborative education platforms. Over the past three years, the Faculty received Beijing municipal awards for undergraduate teaching plans and teaching materials/courseware, and was approved for one Beijing municipal industry-university-research collaborative education platform and two Ministry of Education industry-university collaborative education projects.",
          "Contributed to major teaching achievement awards, national first-class undergraduate course development, excellence in course and thesis management, undergraduate admissions promotion, and professional internship program development.",
        ],
      },
    ],
  },
  {
    id: "head-dept-electronics",
    role: "Head, Department of Electronics",
    unit: "School of Information Science and Technology",
    organization: "Beijing Normal University",
    period: "2015–2019",
    category: "academic-administration",
    responsibilities: [
      "Coordinated undergraduate course scheduling, faculty teaching assignments, and academic resource planning for the Department of Electronics.",
      "Led continuous improvement initiatives for undergraduate teaching quality, curriculum alignment, and learning outcome assessment.",
      "Organized departmental teaching meetings, faculty mentoring activities, and interdisciplinary academic collaboration initiatives.",
      "Supported student academic advising, undergraduate research participation, and career development initiatives within the department.",
      "Promoted practical and project-based learning through laboratory development, enterprise collaboration, and internship integration.",
      "Participated in faculty recruitment, teaching performance evaluation, and academic development activities for junior faculty members.",
      "Coordinated departmental preparation for undergraduate program reviews, academic inspections, and institutional quality assurance processes.",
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
      "Led and coordinated international exchange and global partnership initiatives for undergraduate students within the Faculty of Artificial Intelligence, promoting international academic collaboration and global learning opportunities.",
      "Organized and coordinated overseas summer study and short-term international learning programs with international partner institutions, including Cardiff University (United Kingdom), the University of California, Berkeley (United States) and the University of Ljubljana (Slovenia), with selected students receiving faculty-supported funding opportunities.",
      "Supported international faculty exchange and academic communication activities, including participation in international summer schools, academic visits, and collaborative educational events with overseas universities and research institutions.",
      "Contributed to the establishment of international cooperation bases and overseas talent development partnerships with universities including Cardiff University and Dublin City University (Ireland), supporting the Faculty's internationalization strategy and global engagement objectives.",
      "Established collaborative innovation initiatives with the Manitoba Technology Accelerator (Canada) to provide North American entrepreneurship guidance, and international start-up mentorship opportunities for graduating students interested in global innovation and technology commercialization.",
    ],
  },
  {
    id: "admissions-outreach-leader",
    role: "Group Leader for Undergraduate Admissions Outreach in Middle China",
    organization: "Beijing Normal University",
    period: "2019–2024",
    category: "admissions-outreach",
    responsibilities: [
      "Led undergraduate admissions outreach and recruitment initiatives for Beijing Normal University in Middle China, coordinated a large-scale recruitment and outreach network consisting of high school liaisons, admissions ambassadors, academic advisors, and student outreach representatives.",
      "Expanded and optimized strategic high-quality student source school partnerships across both provinces, establishing multiple new key recruitment base schools and strengthening long-term collaboration with leading secondary schools.",
      "Developed diversified online and offline recruitment and communication channels, including social media groups and platforms, livestream information sessions, educational media platforms, and on-site consultation events, substantially increasing student and parent engagement.",
      "Organized annual large-scale admissions consultation activities during the national college entrance examination period, including online livestream seminars, offline information sessions, and extensive telephone consultation services for prospective students and families.",
      "Strengthened internal university outreach and interdisciplinary student recruitment initiatives by organizing on-campus major information sessions and academic promotion activities to enhance program visibility and attractiveness.",
      "Contributed to significant improvements in undergraduate program recruitment performance and first-choice application rates for Artificial Intelligence and Computer Science-related programs, achieving record-high admission preference rates in 2023.",
      "Supported and coordinated undergraduate international student recruitment initiatives for the Faculty of Artificial Intelligence, including international admissions outreach, program promotion, and communication with prospective international applicants.",
      "Received multiple university-level awards for excellence in undergraduate admissions outreach and recruitment services.",
    ],
  },
];
