import type { Metadata } from "next";
import type { ReactNode } from "react";
import { Navigation } from "@/components/Navigation";
import "./globals.css";

export const metadata: Metadata = {
  title: "RoadSightIQ",
  description: "Offline research prototype for road-scene perception",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body className="font-sans antialiased">
        <header className="border-b border-line bg-surface">
          <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-x-8 gap-y-2 px-4 py-3">
            <span className="text-lg font-semibold">RoadSightIQ</span>
            <Navigation />
          </div>
        </header>
        <p role="note" className="border-b border-line bg-[#fff6df] px-4 py-2 text-center text-sm">
          Offline research on recorded images and clips. Not a driving or safety system: objects are missed, and
          no detections does not mean a clear road.
        </p>
        <main className="mx-auto max-w-7xl px-4 py-6">{children}</main>
      </body>
    </html>
  );
}
