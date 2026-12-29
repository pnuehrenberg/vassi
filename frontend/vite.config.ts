import { readFileSync, readdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { svelte } from "@sveltejs/vite-plugin-svelte";
import tailwindcss from "@tailwindcss/vite";
import type { Plugin } from "vite";
import { defineConfig } from "vitest/config";

/** Licenses of the packages that `app.css` imports. Vite lists only packages with JavaScript. */
function styleLicenses(): Plugin {
  return {
    name: "style-licenses",
    generateBundle() {
      const css = readFileSync(new URL("src/app.css", import.meta.url), "utf8");
      for (const [, name = ""] of css.matchAll(/^@import "((?:@[^/"]+\/)?[^/"]+)/gm)) {
        const folder = new URL(`node_modules/${name}/`, import.meta.url);
        const license = readdirSync(folder).find((file) => /^licen[cs]e/i.test(file));
        if (license === undefined) return this.error(`${name} does not contain its license`);
        this.emitFile({
          type: "asset",
          fileName: `licenses-${name.replace("/", "-")}.md`,
          source: readFileSync(new URL(license, folder)),
        });
      }
    },
  };
}

/** Stop the build if a package has an entry in `licenses.md`, but no license file. */
function checkLicenses(): Plugin {
  return {
    name: "check-licenses",
    generateBundle: {
      order: "post",
      handler(_, bundle) {
        const list = bundle["licenses.md"];
        if (list?.type !== "asset") return this.error("licenses.md is missing");
        for (const entry of `${list.source}`.split(/^## /m).slice(1)) {
          const [title = "", ...text] = entry.split("\n");
          if (text.join("").trim() === "") this.error(`${title} does not contain its license`);
        }
      },
    },
  };
}

export default defineConfig({
  plugins: [tailwindcss(), svelte(), styleLicenses(), checkLicenses()],
  resolve: { alias: { $lib: fileURLToPath(new URL("./src/lib", import.meta.url)) } },
  // A library build does not replace this name, but the components use it.
  define: { "process.env.NODE_ENV": JSON.stringify("production") },
  publicDir: "public",
  build: {
    outDir: "../python/vassi/review/static",
    emptyOutDir: true,
    license: { fileName: "licenses.md" },
    lib: { entry: "src/main.ts", formats: ["es"], fileName: "review" },
  },
});
