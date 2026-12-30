import type { Metadata } from "next";
import { VideoAnalysis } from "@/components/VideoAnalysis";

export const metadata: Metadata = { title: "Video | RoadSightIQ" };

export default function Page() {
  return <VideoAnalysis />;
}
