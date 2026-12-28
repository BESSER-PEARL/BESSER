import React, { createContext, useContext, useEffect, useMemo, useState } from "react";
import { useParams, useSearchParams } from "react-router-dom";
import { apiRequest } from "../../api/generated/client";
import { extractRows } from "./bindingData";
import { useDataVersion } from "./dataVersion";
import { recordPath, recordQuery } from "./recordPath";

/** The record a record page shows: the one its address names ("/order/7"). */
export interface OpenRecord {
  cls?: string;
  // As the API addresses it ("7", or both keys of a link: "3/12"), URL-encoded
  id?: string;
  // What the API needs besides the id: the subclass of a record of an abstract class ("?type=Student")
  query?: string;
  // With its related records and their ids; null until it is loaded
  record: any | null;
  // "several": the address names no subclass and more than one has the id
  status: "none" | "loading" | "ready" | "missing" | "several" | "error";
}

const RecordContext = createContext<OpenRecord>({ record: null, status: "none" });

/** The open record of a record page; its status is "none" on any other page. */
export const useRecord = (): OpenRecord => useContext(RecordContext);

export interface RecordProviderProps {
  cls: string;
  keyFields: string[];
  // Of an abstract class: the field that names the subclass of each record
  typeField?: string;
  children: React.ReactNode;
}

/** Loads the record of a record page for everything on it, and again after every write in the app. */
export const RecordProvider: React.FC<RecordProviderProps> = ({ cls, keyFields, typeField, children }) => {
  const keys = Object.values(useParams());
  const id = keys.map((key) => encodeURIComponent(String(key))).join("/");
  const type = useSearchParams()[0].get(typeField ?? "");
  const source = `${id} ${type}`;
  const dataVersion = useDataVersion();
  const [loaded, setLoaded] = useState<{ source: string; record: any | null; status: OpenRecord["status"] }>();

  useEffect(() => {
    let current = true;
    // From the list in detail, as the tables load it: the answer for one id has no related records
    apiRequest<unknown>("GET", `/${cls.toLowerCase()}/`, { query: { detailed: true, ids: keys.length === 1 ? keys : undefined } })
      .then((data) => {
        const records = extractRows(data).filter((row) =>
          recordPath(row, keyFields) === id && (!type || row[typeField ?? ""] === type));
        const status = records.length === 1 ? "ready" : records.length > 1 ? "several" : "missing";
        if (current) setLoaded({ source, record: status === "ready" ? records[0] : null, status });
      })
      .catch((error) => {
        console.error(`Could not load ${cls} ${id}:`, error);
        // An address with a word where the class counts its records has no record either
        if (current) setLoaded({ source, record: null, status: error?.status === 422 ? "missing" : "error" });
      });
    return () => {
      current = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cls, source, dataVersion]);

  // Of another record: the page stays mounted when its address changes
  const own = loaded?.source === source ? loaded : undefined;
  const open = useMemo<OpenRecord>(
    () => ({ cls, id, query: recordQuery(own?.record, typeField), record: own?.record ?? null, status: own?.status ?? "loading" }),
    [cls, id, typeField, own]);
  return <RecordContext.Provider value={open}>{children}</RecordContext.Provider>;
};
