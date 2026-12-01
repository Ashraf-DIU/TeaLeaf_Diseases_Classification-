import type { Metadata } from "next";
import Link from "next/link";
import "./globals.css";

export const metadata: Metadata = {
  title: "TeaGuard AI - Tea Leaf Disease Detection",
  description: "Upload a tea-leaf photo to detect six leaf conditions with an explainable deep-learning model.",
};

const NAV = [["/", "Detect"], ["/results", "History"], ["/research", "Research"], ["/about", "About"]];

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <header className="border-b border-tea-100 bg-white">
          <nav className="mx-auto flex max-w-5xl items-center justify-between px-4 py-3">
            <Link href="/" className="text-lg font-bold text-tea-800">🍃 TeaGuard AI</Link>
            <ul className="flex gap-4 text-sm font-medium text-slate-600">
              {NAV.map(([href, label]) => <li key={href}><Link href={href} className="hover:text-tea-700">{label}</Link></li>)}
            </ul>
          </nav>
        </header>
        <main className="mx-auto max-w-5xl px-4 py-6">{children}</main>
        <footer className="mx-auto max-w-5xl px-4 pb-8 text-xs text-slate-500">
          TeaGuard AI is a research prototype and decision-support aid, not a substitute for expert diagnosis.
        </footer>
      </body>
    </html>
  );
}
