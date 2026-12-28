import React, { CSSProperties, lazy, Suspense, useEffect, useMemo, useState } from "react";
import { TEXT_COLOR } from "../charts/chartTheme";
import { chartRows, ChartSeries, contentName, isUnnamed } from "./chartData";
import { DataMessage, EMPTY_TEXT, FAILED_TEXT, LOADING_TEXT, UNBOUND_TEXT } from "./DataMessage";
import { useDataVersion } from "./dataVersion";
import { loadRows } from "./loadRows";
import { useOpenRecordKey, useRecordGone } from "./useRecords";

// The chart library is half of the app: a page loads it when it shows a chart. When that fails (no connection, or the
// app was built anew since the page was opened), the page stays and offers to load itself again.
const onDemand = (load: () => Promise<React.ComponentType<any>>) => lazy<React.ComponentType<any>>(() => load().then(
  (component) => ({ default: component }),
  () => ({ default: () => <DataMessage text="Could not load the chart" onRetry={() => window.location.reload()} /> }),
));

const CHARTS = {
  "bar-chart": onDemand(() => import("../charts/BarChartComponent").then((file) => file.BarChartComponent)),
  "line-chart": onDemand(() => import("../charts/LineChartComponent").then((file) => file.LineChartComponent)),
  "pie-chart": onDemand(() => import("../charts/PieChartComponent").then((file) => file.PieChartComponent)),
  "radar-chart": onDemand(() => import("../charts/RadarChartComponent").then((file) => file.RadarChartComponent)),
  "radial-bar-chart": onDemand(() => import("../charts/RadialBarChartComponent").then((file) => file.RadialBarChartComponent)),
};

export interface ChartBlockProps {
  id: string;
  chartType: keyof typeof CHARTS;
  title?: string;
  color?: string;
  chart?: Record<string, any>;
  series?: ChartSeries[];
  // The binding of the chart itself, used when none of its series has one
  dataBinding?: Record<string, any>;
  styles?: CSSProperties;
  className?: string;
}

const boundSeries = ({ series, dataBinding, color }: ChartBlockProps): ChartSeries[] => {
  const bound = (series ?? []).filter((one) => one.endpoint);
  if (bound.length || !dataBinding?.endpoint) return bound;
  return [{
    color,
    ...series?.[0],
    name: series?.[0]?.name || dataBinding.data_field || "count",
    endpoint: dataBinding.endpoint,
    customEndpoint: dataBinding.custom_endpoint,
    labelField: dataBinding.label_field,
    labelType: dataBinding.label_type,
    dataField: dataBinding.data_field,
    filter: dataBinding.filter_expression || dataBinding.filter,
    searchFields: dataBinding.search_fields,
    aggregation: dataBinding.aggregation,
    groupBy: dataBinding.group_by,
    context: dataBinding.context,
    rowKeyFields: dataBinding.row_key_fields,
  }];
};

export const ChartBlock: React.FC<ChartBlockProps> = (props) => {
  const { id, chartType, title, color, chart, styles, className } = props;
  // The records of each series; undefined for one that has never been loaded.
  const [records, setRecords] = useState<Record<string, any[] | undefined>>({});
  const [failed, setFailed] = useState(false);
  const [loading, setLoading] = useState(true);
  const [attempt, setAttempt] = useState(0);
  const dataVersion = useDataVersion();
  // A page passes new objects on each render; only a real change loads the data again.
  const binding = JSON.stringify(boundSeries(props));
  const bound: ChartSeries[] = useMemo(() => JSON.parse(binding), [binding]);
  // On a record page a series can be about the records of the open one
  const context = bound.find((one) => one.context)?.context;
  const recordKey = useOpenRecordKey(context?.key);
  const waiting = Boolean(context) && recordKey === undefined;
  const gone = useRecordGone(context);

  // Another record is open: the records of the last one are not its records
  useEffect(() => {
    setRecords({});
    setFailed(false);
  }, [recordKey]);

  useEffect(() => {
    if (waiting || gone) return;
    let current = true;
    setLoading(true);
    Promise.all(bound.map((one) =>
      loadRows({
        endpoint: one.endpoint!,
        customEndpoint: one.customEndpoint,
        filter: one.filter,
        searchFields: one.searchFields,
        fields: [one.labelField, one.dataField],
        context: one.context,
        recordKey,
        keyFields: one.rowKeyFields,
      }).catch((error) => {
        console.error("[ChartBlock] Could not load", one.endpoint, error);
        return undefined;
      })
    )).then((loaded) => {
      if (!current) return;
      // A failed reload keeps the records of the last one on screen.
      setRecords((last) => Object.fromEntries(bound.map((one, index) => [one.name, loaded[index] ?? last[one.name]])));
      setFailed(loaded.some((rows) => !rows));
      setLoading(false);
    });
    return () => {
      current = false;
    };
  }, [bound, recordKey, waiting, gone, dataVersion, attempt]);

  const data = useMemo(
    () => chartRows(bound, records, { fillPeriods: chartType === "line-chart" }),
    [bound, records, chartType]
  );
  const retry = () => setAttempt((last) => last + 1);

  if (gone) return null;

  const messageInPlace = (text: string) => (
    <div
      id={id}
      className={className ? `bsr-runtime ${className}` : "bsr-runtime"}
      style={{
        width: "100%", minHeight: "400px", color: TEXT_COLOR, ...styles, display: "flex", flexDirection: "column",
        // No chart will come here: only the message takes room
        ...(!bound.length && { height: "auto", minHeight: 0 }),
      }}
    >
      {title && <h3 style={{ textAlign: "center", margin: "0 0 10px", fontSize: "1.17em", lineHeight: 1.5, fontWeight: "bold" }}>{title}</h3>}
      <div style={{ margin: "auto" }}>
        <DataMessage text={text} onRetry={text === FAILED_TEXT ? retry : undefined} />
      </div>
    </div>
  );

  if (!data.length) {
    return messageInPlace(!bound.length ? UNBOUND_TEXT : loading ? LOADING_TEXT : failed ? FAILED_TEXT : EMPTY_TEXT);
  }

  // One series that nobody named: a legend would say nothing, and the tooltip says what the numbers are.
  const unnamed = bound.length === 1 && isUnnamed(bound[0]);
  const byLabel = chartType === "pie-chart" || chartType === "radial-bar-chart";
  const Chart = CHARTS[chartType];
  if (!Chart) return null;
  return (
    <Suspense fallback={messageInPlace(LOADING_TEXT)}>
      <Chart
        id={id}
        title={title}
        color={color}
        data={data}
        series={unnamed ? [{ ...bound[0], label: contentName(bound[0]) }] : bound}
        labelField="name"
        dataField={bound[0].name}
        options={unnamed && !byLabel ? { ...chart, showLegend: false } : chart || {}}
        styles={styles}
        className={className}
      >
        {failed && !loading && (
          <div style={{ textAlign: "center" }}>
            <DataMessage text={FAILED_TEXT} onRetry={retry} />
          </div>
        )}
      </Chart>
    </Suspense>
  );
};
