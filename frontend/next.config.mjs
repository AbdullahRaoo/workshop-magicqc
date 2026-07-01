/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  env: {
    // Django backend (stats/rolls/defects).
    NEXT_PUBLIC_API_BASE: process.env.NEXT_PUBLIC_API_BASE || "http://127.0.0.1:8000",
    // Edge service live MJPEG feed (bounding-boxed frames).
    NEXT_PUBLIC_STREAM_URL:
      process.env.NEXT_PUBLIC_STREAM_URL || "http://127.0.0.1:8090/stream.mjpg",
  },
};
export default nextConfig;
