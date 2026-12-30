import type { Metadata } from "next";
import { ResearchReplay } from "@/components/ResearchReplay";

export const metadata: Metadata = { title: "Research replay | RoadSightIQ" };

export default function Page() {
  return <ResearchReplay />;
}
