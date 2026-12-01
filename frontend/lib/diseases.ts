export interface DiseaseInfo {
  title: string;
  kind: "Healthy" | "Fungal disease" | "Algal disease" | "Insect pest";
  cause: string;
  symptoms: string;
  management: string[];
  tone: "good" | "warn" | "bad";
}

// General, educational information only - confirm locally before treatment decisions.
export const DISEASES: Record<string, DiseaseInfo> = {
  healthy: {
    title: "Healthy leaf", kind: "Healthy", tone: "good",
    cause: "No visible disease or pest damage in the image.",
    symptoms: "Uniform green colour, intact margins, no lesions or holes.",
    management: ["Keep up regular scouting and balanced nutrition.", "Good drainage and pruning help prevent disease."],
  },
  "tea algal leaf spot": {
    title: "Algal leaf spot", kind: "Algal disease", tone: "warn",
    cause: "Usually caused by a parasitic green alga (Cephaleuros); favoured by humidity, shade and stressed plants.",
    symptoms: "Raised, circular, velvety spots that are often orange to rusty brown.",
    management: ["Improve drainage and air circulation; prune shade where appropriate.", "Maintain balanced nutrition to reduce plant stress.", "Use copper-based products only as locally recommended."],
  },
  helopeltis: {
    title: "Helopeltis (tea mosquito bug) damage", kind: "Insect pest", tone: "bad",
    cause: "Feeding by sap-sucking Helopeltis bugs on tender shoots and leaves.",
    symptoms: "Small dark, sunken puncture spots that can merge; distorted or drying young shoots.",
    management: ["Scout tender shoots regularly, especially in humid, cloudy weather.", "Follow integrated pest management practice.", "Use pesticides only as recommended by your local tea research institute."],
  },
  "gray blight": {
    title: "Gray blight", kind: "Fungal disease", tone: "warn",
    cause: "A fungal disease (Pestalotiopsis) that commonly enters through wounds and damaged tissue.",
    symptoms: "Irregular brown patches that turn grey with concentric rings, often with tiny black dots.",
    management: ["Avoid leaf injury during plucking and handling.", "Remove and destroy heavily infected material.", "Use fungicides only as locally recommended."],
  },
  "brown blight": {
    title: "Brown blight", kind: "Fungal disease", tone: "warn",
    cause: "A fungal leaf disease (Colletotrichum) that is more common on mature or stressed leaves.",
    symptoms: "Brown irregular spots, often with concentric ring patterns, that can spread over the leaf.",
    management: ["Maintain balanced nutrition and good field hygiene.", "Improve air flow and avoid prolonged leaf wetness where possible.", "Use fungicides only as locally recommended."],
  },
  caterpillar: {
    title: "Caterpillar damage", kind: "Insect pest", tone: "bad",
    cause: "Leaf-chewing caterpillars (larvae of several moth species).",
    symptoms: "Holes, notches and ragged leaf margins; sometimes visible droppings or larvae.",
    management: ["Hand-pick larvae on small areas; monitor with traps where available.", "Biological options (e.g. Bacillus thuringiensis) may be suitable.", "Follow local integrated pest management advice."],
  },
};

export function diseaseInfo(name: string): DiseaseInfo | undefined {
  return DISEASES[name.trim().toLowerCase()];
}
