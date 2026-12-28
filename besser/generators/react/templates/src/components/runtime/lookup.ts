// A relationship to another class as a form edits it: a select of the related
// class's records. Shared by the table's create/edit dialog and bound forms.
import { apiRequest } from "../../api/generated/client";
import { extractRows } from "./bindingData";
import { formatValue } from "./humanize";

export interface LookupTarget {
  // The related class
  entity?: string;
  // Its attribute shown for each record, and the type of that attribute
  lookupField?: string;
  lookupType?: string;
  // Its identifying attribute (not necessarily `id`) and that attribute's type
  targetField?: string;
  targetType?: string;
}

/** The records of a class, as the options of a relationship field. */
export const fetchLookupOptions = async (entity: string): Promise<any[]> => {
  return extractRows(await apiRequest<unknown>("GET", `/${entity.toLowerCase()}/`));
};

// Canonical value of a related record: the target class's identifying
// attribute. Falls back to `id`, then to the display field, for older metadata.
export const lookupOptionValue = (target: LookupTarget, option: any): string => {
  const candidates = [target.targetField, "id", target.lookupField];
  for (const key of candidates) {
    if (key && option?.[key] !== undefined && option?.[key] !== null) {
      return String(option[key]);
    }
  }
  return "";
};

/** The text shown for a related record: a date as a person reads it. A record
 * with no such value is named by its key (the class's own, not always `id`). */
export const lookupOptionLabel = (target: LookupTarget, option: any): string => {
  const label = formatValue(option[target.lookupField ?? ""], target.lookupType);
  if (label) return label;
  const key = lookupOptionValue({ ...target, lookupField: undefined }, option);
  return key ? `ID: ${key}` : "";
};

// HTML selects store strings. Convert numeric keys only; e.g. Room.number='001'
// is a string identifier and must never become the different identifier 1.
export const coerceLookupTarget = (target: LookupTarget, value: any): string | number | null => {
  if (value === undefined || value === null || value === '') return null;
  const type = (target.targetType ?? 'int').toLowerCase();
  if (!['int', 'integer', 'float', 'double', 'number'].includes(type)) return String(value);
  const numeric = Number(value);
  if (!Number.isFinite(numeric) || (['int', 'integer'].includes(type) && !Number.isInteger(numeric))) return null;
  return numeric;
};
