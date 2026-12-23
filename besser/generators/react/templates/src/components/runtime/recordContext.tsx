import React, { createContext, useContext, useEffect, useMemo, useState } from "react";
import { useParams } from "react-router-dom";
import { apiRequest } from "../../api/generated/client";
import { extractRows } from "./bindingData";
import { useDataVersion } from "./dataVersion";
import { recordPath } from "./recordPath";

/** The record a record page shows: the one its address names ("/order/7"). */
export interface OpenRecord {
  cls?: string;
  // As the API addresses it ("7", or both keys of a link: "3/12"), URL-encoded
  id?: string;
  // With its related records and their ids; null until it is loaded
  record: any | null;
  status: "none" | "loading" | "ready" | "missing" | "error";
}

const RecordContext = createContext<OpenRecord>({ record: null, status: "none" });

/** The open record of a record page; its status is "none" on any other page. */
export const useRecord = (): OpenRecord => useContext(RecordContext);

export interface RecordProviderProps {
  cls: string;
  keyFields: string[];
  children: React.ReactNode;
}

/** Loads the record of a record page for everything on it, and again after every write in the app. */
export const RecordProvider: React.FC<RecordProviderProps> = ({ cls, keyFields, children }) => {
  const id = Object.values(useParams()).map((key) => encodeURIComponent(String(key))).join("/");
  const dataVersion = useDataVersion();
  const [loaded, setLoaded] = useState<{ id: string; record: any | null; status: OpenRecord["status"] }>();

  useEffect(() => {
    let current = true;
    // The list in detail, as the tables load it: the answer for one id has no related records
    apiRequest<unknown>("GET", `/${cls.toLowerCase()}/`, { query: { detailed: true } })
      .then((data) => {
        const record = extractRows(data).find((row) => recordPath(row, keyFields) === id) ?? null;
        if (current) setLoaded({ id, record, status: record ? "ready" : "missing" });
      })
      .catch((error) => {
        console.error(`Could not load ${cls} ${id}:`, error);
        if (current) setLoaded({ id, record: null, status: "error" });
      });
    return () => {
      current = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cls, id, dataVersion]);

  // Of another record: the page stays mounted when its address changes
  const own = loaded?.id === id ? loaded : undefined;
  const open = useMemo<OpenRecord>(
    () => ({ cls, id, record: own?.record ?? null, status: own?.status ?? "loading" }), [cls, id, own]);
  return <RecordContext.Provider value={open}>{children}</RecordContext.Provider>;
};
