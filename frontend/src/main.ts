/** The custom element `<vassi-review base="URL of the server">`. */

import { mount, unmount } from "svelte";
import styles from "./app.css?inline";
import { App } from "./lib/app.svelte.ts";
import Widget from "./views/Widget.svelte";

const sheet = new CSSStyleSheet();
sheet.replaceSync(styles);

/** Rules for `@property` only have an effect in the page, not in a shadow root. */
function registerProperties() {
  const rules = [...sheet.cssRules].filter((rule) => rule instanceof CSSPropertyRule);
  const properties = new CSSStyleSheet();
  properties.replaceSync(rules.map(({ cssText }) => cssText).join("\n"));
  document.adoptedStyleSheets.push(properties);
}

class VassiReview extends HTMLElement {
  static observedAttributes = ["base"];
  private view: Record<string, unknown> | null = null;

  connectedCallback() {
    // JupyterLab would run its keyboard shortcuts while the user types in the widget.
    this.setAttribute("data-lm-suppress-shortcuts", "true");
    const base = this.getAttribute("base");
    if (this.view || base === null) return;
    const target = this.shadowRoot ?? this.createRoot();
    const app = new App(new URL(base, document.baseURI).href);
    this.view = mount(Widget, { target, props: { app } });
  }

  private createRoot(): ShadowRoot {
    const root = this.attachShadow({ mode: "open" });
    root.adoptedStyleSheets = [sheet];
    // JupyterLab prevents line breaks in a cell, and with them the Enter key in a form.
    root.addEventListener("beforeinput", (event) => event.stopPropagation());
    return root;
  }

  attributeChangedCallback(_name: string, before: string | null, after: string | null) {
    if (!this.isConnected || before === after) return;
    this.disconnectedCallback();
    this.connectedCallback();
  }

  disconnectedCallback() {
    if (this.view) void unmount(this.view);
    this.view = null;
  }
}

if (!customElements.get("vassi-review")) {
  registerProperties();
  customElements.define("vassi-review", VassiReview);
}
