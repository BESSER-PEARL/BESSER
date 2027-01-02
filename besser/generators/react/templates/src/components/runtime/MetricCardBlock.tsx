import React, { CSSProperties, useEffect, useState } from "react";
import { MetricCardComponent } from "../charts/MetricCardComponent";
import { aggregate, normalizeAggregation } from "./aggregate";
import { DataMessage, FAILED_TEXT, UNBOUND_TEXT } from "./DataMessage";
import { useDataVersion } from "./dataVersion";
import { loadRows } from "./loadRows";
import { useOpenRecordKey, useRecordGone } from "./useRecords";

export interface MetricCardBlockProps {
  id: string;
  metric?: Record<string, any>;
  dataBinding?: Record<string, any>;
  styles?: CSSProperties;
  className?: string;
}

// The card's value over all records: its aggregation over the bound field,
// else the field's sum, else the number of records.
const metricValue = (data: any[], dataField?: string, aggregation?: string): number | null => {
  const resolved = normalizeAggregation(aggregation) ?? "sum";
  return aggregate(data, dataField ? resolved : "count", dataField);
};

export const MetricCardBlock: React.FC<MetricCardBlockProps> = ({
  id,
  metric,
  dataBinding,
  styles,
  className,
}) => {
  // Null until there is a value: a 0 would read as a real one.
  const [value, setValue] = useState<number | null>(null);
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const dataVersion = useDataVersion();
  const endpoint = dataBinding?.endpoint;
  // On a record page the card can be about the records of the open one
  const context = dataBinding?.context;
  const recordKey = useOpenRecordKey(context?.key);
  const waiting = Boolean(context) && recordKey === undefined;
  const gone = useRecordGone(context);

  // Another record is open: the figure of the last one is not its figure
  useEffect(() => {
    setValue(null);
    setFailed(false);
  }, [recordKey]);

  useEffect(() => {
    if (!endpoint || waiting || gone) return;
    let current = true;
    loadRows({
      endpoint,
      customEndpoint: dataBinding?.custom_endpoint,
      filter: dataBinding?.filter_expression || dataBinding?.filter,
      searchFields: dataBinding?.search_fields,
      fields: [dataBinding?.data_field],
      context,
      recordKey,
      keyFields: dataBinding?.row_key_fields,
    })
      .then((data) => {
        if (!current) return;
        setValue(metricValue(data, dataBinding?.data_field, dataBinding?.aggregation));
        setFailed(false);
      })
      .catch((error) => {
        console.error("[MetricCardBlock] Could not load", endpoint, error);
        // The last value stays.
        if (current) setFailed(true);
      });
    return () => {
      current = false;
    };
  }, [
    endpoint,
    dataBinding?.custom_endpoint,
    dataBinding?.filter,
    dataBinding?.filter_expression,
    dataBinding?.data_field,
    dataBinding?.aggregation,
    // eslint-disable-next-line react-hooks/exhaustive-deps
    JSON.stringify(context),
    recordKey,
    waiting,
    gone,
    attempt,
    dataVersion,
  ]);

  if (gone) return null;

  return (
    <MetricCardComponent
      id={id}
      metric-title={metric?.metricTitle}
      format={metric?.format}
      value-color={metric?.valueColor}
      value-size={metric?.valueSize}
      value={value}
      styles={styles}
      className={className}
    >
      {!endpoint && <DataMessage text={UNBOUND_TEXT} />}
      {failed && <DataMessage text={FAILED_TEXT} onRetry={() => setAttempt((last) => last + 1)} />}
    </MetricCardComponent>
  );
};
