import react from "@vitejs/plugin-react";
import https from "node:https";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";

const providerAgent = new https.Agent({ family: 4, keepAlive: true });
const root = path.dirname(fileURLToPath(import.meta.url));

export default defineConfig({
  plugins: [react()],
  clearScreen: false,
  resolve: {
    alias: {
      "@joint-studio/core": path.resolve(root, "src/core/index.ts"),
    },
  },
  optimizeDeps: {
    include: ["three", "@react-three/fiber", "@react-three/drei", "three-stdlib"],
    exclude: ["hls.js", "@mediapipe/tasks-vision"],
  },
  server: {
    host: "127.0.0.1",
    port: 5173,
    strictPort: true,
    proxy: {
      "/__gallery_agents/cursor": {
        target: "https://api.cursor.com",
        changeOrigin: true,
        agent: providerAgent,
        rewrite: (p) => p.replace(/^\/__gallery_agents\/cursor/, ""),
      },
      "/__gallery_agents/claude": {
        target: "https://api.anthropic.com",
        changeOrigin: true,
        agent: providerAgent,
        rewrite: (p) => p.replace(/^\/__gallery_agents\/claude/, ""),
      },
      "/__gallery_agents/deepseek": {
        target: "https://api.deepseek.com",
        changeOrigin: true,
        agent: providerAgent,
        rewrite: (p) => p.replace(/^\/__gallery_agents\/deepseek/, ""),
      },
      "/__gallery_agents/grok": {
        target: "https://api.x.ai",
        changeOrigin: true,
        agent: providerAgent,
        rewrite: (p) => p.replace(/^\/__gallery_agents\/grok/, ""),
      },
    },
  },
  build: {
    target: "safari14",
    chunkSizeWarningLimit: 2000,
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes("node_modules/three") || id.includes("node_modules/@react-three")) {
            return "three";
          }
          if (
            id.includes("node_modules/react-dom") ||
            id.includes("node_modules/react/") ||
            id.includes("node_modules/scheduler")
          ) {
            return "react";
          }
          if (id.includes("node_modules/@fontsource")) {
            return "fonts";
          }
          if (id.includes(`${path.sep}src${path.sep}core${path.sep}`)) {
            return "joint-studio-core";
          }
          return undefined;
        },
      },
    },
  },
});
