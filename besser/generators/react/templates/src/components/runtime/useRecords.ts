// The records a table or a list shows: those of its class or, on a record page, those related to the open record.
import { useEffect, useState } from "react";
import { useParams } from "react-router-dom";
import { apiRequest } from "../../api/generated/client";
import { extractRows } from "./bindingData";
import { useDataVersion } from "./dataVersion";
import { KeptValue, keptPayload } from "./formData";
import { loadCount } from "./loadRows";
import { OpenRecord, useRecord } from "./recordContext";

/** How the records relate to the open record (`data_binding.context`). */
export interface RecordContext {
  // GET: the records of a to-many end
  list?: string;
  // DELETE plus a record's key: takes a record off a many-to-many end, the record itself is kept
  remove?: string;
  // The end that leads back from a record to the open one, and the key attribute of the latter
  end?: string;
  key?: string;
  // The open record has at most one of them
  single?: boolean;
  // A new record that cannot name the open one is linked to it afterwards, by its key `added_key`:
  // POST to this path plus the key, or an update of the `field` of the open record
  add?: string;
  owner?: { endpoint: string; field: string; many?: boolean; kept: KeptValue[] };
  added_key?: string;
}

/** The key of the record a record page shows: the one of its address or, for a link of an association class, which
    has two there, the `keyField` of the loaded record. Undefined on any other page, and until that is loaded. */
export const useOpenRecordKey = (keyField = "id"): string | undefined => {
  const { record } = useRecord();
  const parts = Object.values(useParams()).filter((part): part is string => Boolean(part));
  if (parts.length < 2) return parts[0];
  return record?.[keyField] === undefined ? undefined : String(record[keyField]);
};

/** Whether the page shows no record for a component that is about the open one: the page says so once, the
    component shows nothing. */
export const useRecordGone = (context: RecordContext | undefined): boolean => {
  const { status } = useRecord();
  return Boolean(context) && (status === "missing" || status === "several");
};

/** A path of `RecordContext` for one open record: "/author/{author_id}/books/" -> "/author/7/books/". */
export const contextPath = (template: string, recordKey: string): string =>
  template.replace(/\{[^}]+\}/, () => encodeURIComponent(recordKey));

/** Links a record that was just added to the open one. */
export const linkAdded = async (added: any, context: RecordContext, recordKey: string, open: OpenRecord): Promise<void> => {
  const { add, owner, added_key: keyField = "id" } = context;
  const key = added[keyField];
  if (add) {
    await apiRequest("POST", `${contextPath(add, recordKey)}${encodeURIComponent(key)}/`, { body: {} });
  } else if (owner) {
    const others = owner.many
      ? extractRows(await apiRequest<unknown>("GET", contextPath(context.list!, recordKey))).map((row) => row[keyField])
      : [];
    await apiRequest("PUT", `${owner.endpoint}${open.id}/${open.query}`, {
      body: { ...keptPayload(owner.kept, open.record), [owner.field]: owner.many ? [...others, key] : key },
    });
  }
};

// The keys of more records make an address that is too long for some servers: then all records are loaded
const MOST_IDS = 100;

/** Whether a record leads to the open one: through its foreign key, or through the related record(s) it carries. */
export const isRelatedTo = (record: any, context: RecordContext, recordKey: string): boolean => {
  const related = record?.[context.end ?? ""];
  const keys = related && typeof related === "object"
    ? (Array.isArray(related) ? related : [related]).map((item: any) => item?.[context.key ?? "id"])
    : [record?.[`${context.end}_id`]];
  return keys.some((key: any) => key !== undefined && key !== null && String(key) === recordKey);
};

/** The records of an endpoint or, with a `context`, those of them that are related to the record `recordKey`. */
export const loadRecords = async (endpoint: string, detailed: boolean, context: RecordContext | undefined,
                                  recordKey: string | undefined, keyFields: string[]): Promise<any[]> => {
  const query = detailed ? { detailed: true } : undefined;
  if (!context) {
    return extractRows(await apiRequest<unknown>("GET", endpoint, { query }));
  }
  if (recordKey === undefined) return [];
  // That route carries no related records, which a relation column needs: it only says which rows to load.
  const related = context.list
    ? extractRows(await apiRequest<unknown>("GET", contextPath(context.list, recordKey)))
    : undefined;
  if (related?.length === 0) return [];
  const ids = related && keyFields.length === 1 && related.length <= MOST_IDS
    ? related.map((row) => row?.[keyFields[0]])
    : undefined;
  const rows = extractRows(await apiRequest<unknown>("GET", endpoint, { query: { detailed: true, ids } }));
  if (!related) {
    return rows.filter((row) => isRelatedTo(row, context, recordKey));
  }
  const keyOf = (row: any) => JSON.stringify(keyFields.map((field) => row?.[field]));
  const keys = new Set(related.map(keyOf));
  return rows.filter((row) => keys.has(keyOf(row)));
};

// How many records a table that takes them in parts asks for: the next step when somebody pages on, or all at once
const PARTS = [200, 1000, Infinity];

/** The first `size` records of a class, and how many it has: all of them when the backend does not tell the number. */
const loadPart = async (endpoint: string, detailed: boolean, size: number): Promise<{ rows: any[]; total: number }> => {
  const load = async (limit?: number) => extractRows(
    await apiRequest<unknown>("GET", endpoint, { query: { ...(detailed && { detailed: true }), ...(limit && { limit }) } }));
  const [first, count] = await Promise.all([
    load(size < Infinity ? size : undefined),
    size < Infinity ? loadCount(endpoint) : 0,
  ]);
  const rows = count === undefined && first.length >= size ? await load() : first;
  return { rows, total: Math.max(count ?? 0, rows.length) };
};

/** What a table has when `rows` are only the first of `total` records, with what loads the others. */
export interface Part {
  total: number;
  // The last request for more of them got no answer
  failed?: boolean;
  more: () => void;
  all: () => void;
}

interface Loaded {
  source: string;
  rows?: any[];
  total?: number;
  failed?: boolean;
}

/**
 * The records behind a data binding, loaded again after every write in the app. `rows` stay while they are
 * loaded again, also when that fails, and are undefined until the first answer; `failed` tells that the last
 * request got none, and `gone` that the record they belong to does not exist: the page says so once, not in each
 * of its lists. With `inParts` a long list starts with its first records, and `part` loads the others.
 */
export const useRecords = (dataBinding: Record<string, any> | undefined, detailed: boolean, inParts = false) => {
  const endpoint: string | undefined = dataBinding?.endpoint;
  const context: RecordContext | undefined = dataBinding?.context;
  const keyFields: string[] = dataBinding?.row_key_fields ?? ["id"];
  const openRecord = useOpenRecordKey(context?.key);
  const recordKey = context ? openRecord : undefined;
  const recordStatus = useRecord().status;
  const gone = useRecordGone(context);
  const waiting = Boolean(context) && recordKey === undefined && recordStatus === "loading";
  const dataVersion = useDataVersion();
  const [attempt, setAttempt] = useState(0);
  const [step, setStep] = useState(0);
  const [loaded, setLoaded] = useState<Loaded>({ source: "" });
  const source = JSON.stringify([endpoint, detailed, context, recordKey]);

  useEffect(() => {
    if (!endpoint || waiting) return;
    let current = true;
    const loading: Promise<Omit<Loaded, "source">> = inParts
      ? loadPart(endpoint, detailed, PARTS[step])
      : loadRecords(endpoint, detailed, context, recordKey, keyFields).then((rows) => ({ rows }));
    loading
      .then((answer) => current && setLoaded({ source, ...answer }))
      .catch((error) => {
        console.error(`Could not load ${endpoint}:`, error);
        if (current) setLoaded((last) => ({ ...(last.source === source && last), source, failed: true }));
      });
    return () => {
      current = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [source, waiting, dataVersion, attempt, step]);

  const own = loaded.source === source ? loaded : undefined;
  const part: Part | undefined = own?.rows && own.rows.length < (own.total ?? 0)
    ? {
        total: own.total!,
        failed: own.failed,
        more: () => setStep(PARTS.findIndex((size) => size > own.rows!.length)),
        all: () => setStep(PARTS.length - 1),
      }
    : undefined;
  return {
    part,
    rows: endpoint ? own?.rows : [],
    // The related records of an unknown record fail before the page knows that there is none
    failed: Boolean(own?.failed) && !(context && recordStatus === "loading"),
    gone,
    retry: () => setAttempt((count) => count + 1),
    recordKey,
  };
};
