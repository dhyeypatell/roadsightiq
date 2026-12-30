import type { Metadata } from "next";
import { EvaluationReport } from "@/components/EvaluationReport";

export const metadata: Metadata = { title: "Evaluation | RoadSightIQ" };

export default function Page() {
  return <EvaluationReport />;
}
