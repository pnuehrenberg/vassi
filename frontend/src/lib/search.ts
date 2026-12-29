/** Search in a list of options. */

/**
 * The options whose text contains `search`, without regard to case. An equal text comes first, then
 * the ones that start with it.
 */
export function findMatches<Option>(
  options: Option[],
  search: string,
  text: (option: Option) => string,
): Option[] {
  const wanted = search.trim().toLowerCase();
  if (wanted === "") return options;
  const rank = (option: Option) => {
    const candidate = text(option).toLowerCase();
    if (candidate === wanted) return 0;
    return candidate.startsWith(wanted) ? 1 : 2;
  };
  return options
    .filter((option) => text(option).toLowerCase().includes(wanted))
    .toSorted((a, b) => rank(a) - rank(b));
}
