import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Contract Auditor LLM",
  description: "Schema-validated commercial contract clause review, powered by a fine-tuned language model.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body>{children}</body>
    </html>
  );
}
