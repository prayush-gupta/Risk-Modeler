import { defineConfig } from "vite";
import tailwind from "tailwindcss";
import { readFileSync } from "node:fs";
const plotly = readFileSync(
  new URL("./node_modules/plotly.js-dist-min/plotly.min.js", import.meta.url),
);
const pages = process.env.PAGES_DEMO === "1";
export default defineConfig({
  base: "./",
  build: { outDir: pages ? "dist-pages" : "dist" },
  css: {
    postcss: {
      plugins: [tailwind({ content: ["./index.html", "./public/*.js"] })],
    },
  },
  plugins: [
    {
      name: "local-plotly",
      transformIndexHtml(html) {
        return pages ? html.replace("<body ", '<body data-demo="true" ') : html;
      },
      configureServer(server) {
        // The original service only exposes model metadata through its workspace.
        // Keep the bridge read-only and disabled for isolated development servers.
        server.middlewares.use("/original-models", async (req, res) => {
          res.setHeader("Content-Type", "application/json");
          if (req.method !== "GET" || req.url !== "/") {
            res.statusCode = 404;
            res.end("{}");
            return;
          }
          const origin = process.env.ORIGINAL_API_URL ?? "";
          if (!origin) {
            res.end("[]");
            return;
          }
          try {
            const response = await fetch(origin + "/api/workspace", {
              signal: AbortSignal.timeout(3500),
            });
            if (!response.ok) throw Error();
            const { registered_models } = await response.json();
            res.end(JSON.stringify(registered_models));
          } catch {
            res.statusCode = 503;
            res.end('{"detail":"Original service unavailable"}');
          }
        });
        server.middlewares.use("/plotly.min.js", (_req, res) => {
          res.setHeader("Content-Type", "application/javascript");
          res.end(plotly);
        });
      },
      generateBundle() {
        if (pages)
          this.emitFile({
            type: "asset",
            fileName: "demo.json",
            source: readFileSync("demo.json"),
          });
        this.emitFile({
          type: "asset",
          fileName: "plotly.min.js",
          source: plotly,
        });
      },
    },
  ],
  server: {
    port: 5174,
    proxy: { "/api/": process.env.API_URL || "http://127.0.0.1:8000" },
    fs: { deny: ["**/.qa*/**", "**/.npm-cache/**", "**/.env*"] },
  },
});
