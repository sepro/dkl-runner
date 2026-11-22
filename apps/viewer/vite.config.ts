import { defineConfig } from "vite";

// base "./" so the built viewer works from any folder (and as a published page).
export default defineConfig({ base: "./", build: { outDir: "dist" } });
