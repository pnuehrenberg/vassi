/** Entry of a column or label. Its name can be that of a method that every object has. */
export const entryOf = <T>(record: Record<string, T>, key: string): T | undefined =>
  Object.hasOwn(record, key) ? record[key] : undefined;
