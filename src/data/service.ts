import { bnuCollegeName } from "./profile";

export type ServiceCategory =
  | "Editorial Board"
  | "National & Municipal Committees"
  | "Conference Leadership"
  | "University & Faculty Governance";

export interface ServiceEntry {
  id: string;
  role: string;
  organization: string;
  period: string;
  category: ServiceCategory;
}

export const serviceEntries: ServiceEntry[] = [
  {
    id: "svc-elsevier-iot",
    role: "Editorial Board Member",
    organization:
      "Internet of Things (international journal published by Elsevier)",
    period: "2019",
    category: "Editorial Board",
  },
  {
    id: "svc-nacehe-chair",
    role: "Chair, Teacher Education Special Committee",
    organization:
      "National Association for Computer Education in Higher Education",
    period: "2022–2025",
    category: "National & Municipal Committees",
  },
  {
    id: "svc-beijing-iot-council",
    role: "Standing Council Member",
    organization: "Beijing Internet of Things Society",
    period: "2019–Present",
    category: "National & Municipal Committees",
  },
  {
    id: "svc-iiki-pc",
    role: "Program Committee Member and Session Chair",
    organization:
      "International Conference on Identification, Information and Knowledge in the Internet of Things (IIKI)",
    period: "2015–2021",
    category: "Conference Leadership",
  },
  {
    id: "svc-vice-dean",
    role: "Vice Dean",
    organization:
      "Faculty of Artificial Intelligence, Beijing Normal University",
    period: "2019–2024",
    category: "University & Faculty Governance",
  },
  {
    id: "svc-deputy-chair-tsc",
    role: "Deputy Chair, Faculty Teaching Steering Committee",
    organization:
      "Faculty of Artificial Intelligence, Beijing Normal University",
    period: "2019–2024",
    category: "University & Faculty Governance",
  },
  {
    id: "svc-student-dev-committee",
    role: "Member, Student Development Advisory Committee",
    organization: "Beijing Normal University",
    period: "2019–2024",
    category: "University & Faculty Governance",
  },
  {
    id: "svc-head-electronics",
    role: "Head, Department of Electronics",
    organization: `${bnuCollegeName}, Beijing Normal University`,
    period: "2015–2019",
    category: "University & Faculty Governance",
  },
  {
    id: "svc-faculty-congress",
    role: "Representative",
    organization:
      "Beijing Normal University Faculty and Staff Congress / Labor Union Congress",
    period: "2012–2016",
    category: "University & Faculty Governance",
  },
];
