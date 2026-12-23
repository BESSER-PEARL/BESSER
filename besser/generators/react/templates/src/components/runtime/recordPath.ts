// The path segment(s) that address a record in the REST API: its key fields in the backend's route order
// (both foreign keys of an association class), else its id. Each value is URL-encoded, so a key with "#"
// or "?" addresses its own record. Undefined when the record carries no key.
export const recordPath = (record: any, keyFields?: string[]): string | undefined => {
  const present = (value: any) => value !== undefined && value !== null;
  const keys = (keyFields ?? []).map((field) => record?.[field]);
  if (keys.length > 0 && keys.every(present)) {
    return keys.map((key) => encodeURIComponent(String(key))).join("/");
  }
  const id = record?.id ?? record?.ID ?? record?.Id;
  return present(id) ? encodeURIComponent(String(id)) : undefined;
};
