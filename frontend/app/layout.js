import "./globals.css";

export const metadata = {
  title: "MagicQC — Fabric Inspection Console",
  description: "Real-time fabric defect detection quality console",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
