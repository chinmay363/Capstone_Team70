import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = { title: "HP-RAG", description: "Protected enterprise retrieval" };

export default function Layout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body>{children}</body></html>;
}
