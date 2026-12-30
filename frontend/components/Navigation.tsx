"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const PAGES = [
  { href: "/", name: "Image analysis" },
  { href: "/video", name: "Video analysis" },
  { href: "/evaluation", name: "Evaluation" },
  { href: "/research", name: "Research replay" },
];

export function Navigation() {
  const path = usePathname();
  return (
    <nav aria-label="Main" className="flex flex-wrap gap-x-5 text-sm">
      {PAGES.map(({ href, name }) => (
        <Link
          key={href}
          href={href}
          aria-current={path === href ? "page" : undefined}
          className="border-b-2 border-transparent py-1 text-muted hover:text-ink aria-[current=page]:border-accent aria-[current=page]:font-medium aria-[current=page]:text-ink"
        >
          {name}
        </Link>
      ))}
    </nav>
  );
}
