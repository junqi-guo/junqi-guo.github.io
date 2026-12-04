import { publications } from "./publications";

const selections = [
  { id: "j-2021-guo-sensors", area: "Classroom teaching assessment", inResearch: true },
  { id: "c-2024-zheng-smc", area: "Knowledge tracing" },
  { id: "j-2020-guo-spe-cognitive", area: "Learning analytics", inResearch: true },
  { id: "j-2019-yu-spe", area: "Visual reasoning in education" },
  { id: "j-2022-guo-biosensors", area: "Wearable sensing", inResearch: true },
  { id: "j-2025-wu-cje", area: "Image retrieval" },
];

const publicationsById = new Map(publications.map((publication) => [publication.id, publication]));

export const selectedPublications = selections.map((selection) => {
  const publication = publicationsById.get(selection.id);
  if (!publication) throw new Error(`Unknown selected publication: ${selection.id}`);
  return { ...selection, publication };
});
