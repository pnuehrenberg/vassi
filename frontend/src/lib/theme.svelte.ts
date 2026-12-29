/** Light or dark colors, as in JupyterLab, on the page around the element, or in the browser. */

const LIGHT_ATTRIBUTE = "data-jp-theme-light";
const media = matchMedia("(prefers-color-scheme: dark)");

function isDark(): boolean {
  const light = document.body.getAttribute(LIGHT_ATTRIBUTE);
  if (light !== null) return light === "false";
  // The documentation has a switch for its colors.
  const { colorScheme } = getComputedStyle(document.documentElement);
  return colorScheme === "dark" || (colorScheme !== "light" && media.matches);
}

export class Theme {
  dark = $state(isDark());

  /** Has to be called while a component is initialized. */
  constructor() {
    $effect(() => {
      const update = () => (this.dark = isDark());
      const observer = new MutationObserver(update);
      observer.observe(document.body, { attributeFilter: [LIGHT_ATTRIBUTE] });
      observer.observe(document.documentElement, { attributes: true });
      media.addEventListener("change", update);
      return () => {
        observer.disconnect();
        media.removeEventListener("change", update);
      };
    });
  }
}
