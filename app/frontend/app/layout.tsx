import "./globals.css";
import type { Metadata, Viewport } from "next";

export const metadata: Metadata = {
  title: "Kairos | Search inside videos, with answers you can trust",
  description:
    "Find the exact moment in a video by what is said, shown or written on screen. Cited, verified answers with guardrails against hallucination and prompt injection.",
};

export const viewport: Viewport = {
  themeColor: "#09090b",
  colorScheme: "dark",
  width: "device-width",
  initialScale: 1,
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-[#09090b] font-sans text-zinc-50 antialiased selection:bg-amber-400/30">
        {children}
      </body>
    </html>
  );
}
