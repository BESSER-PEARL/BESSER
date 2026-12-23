import React from "react";
import { APP_CURRENCY } from "./currency";
import { formatValue } from "./humanize";

// How a column shows its values; "auto" follows the type of the attribute.
export type FieldFormat = "auto" | "number" | "currency" | "percent" | "badge" | "link" | "image";

const NUMBER_FORMATS: Partial<Record<FieldFormat, Intl.NumberFormatOptions>> = {
  number: { maximumFractionDigits: 2 },
  currency: { style: "currency", currency: APP_CURRENCY },
  // 25 is 25 %, as on a metric card
  percent: { style: "unit", unit: "percent", maximumFractionDigits: 2 },
};

/** A value as text, by the format of its column and the type of its attribute. */
export const formatField = (value: any, type?: string, format?: FieldFormat): string => {
  const options = format && NUMBER_FORMATS[format];
  return options && typeof value === "number"
    ? new Intl.NumberFormat(undefined, options).format(value)
    : formatValue(value, type);
};

/** The address a text links to: http, https and mailto only, since the text comes from the app's users. */
export const linkTarget = (value: any): string | undefined => {
  const text = typeof value === "string" ? value.trim() : "";
  if (/^(https?:\/\/|mailto:)\S+$/i.test(text)) return text;
  return /^[^\s@:/]+@[^\s@:/]+\.[^\s@:/]+$/.test(text) ? `mailto:${text}` : undefined;
};

/** The address of a picture: http and https only. */
export const imageSource = (value: any): string | undefined => {
  const target = linkTarget(value);
  return target && /^https?:/i.test(target) ? target : undefined;
};

const BADGE_COLORS = [
  ["#dbeafe", "#1e40af"], ["#dcfce7", "#166534"], ["#fef3c7", "#92400e"],
  ["#fce7f3", "#9d174d"], ["#ede9fe", "#5b21b6"], ["#e2e8f0", "#334155"],
];

/** A value on a coloured background: an enumeration's by its place among `options`, another one by its text. */
export const Badge: React.FC<{ value: any; type?: string; options?: string[] }> = ({ value, type, options }) => {
  const text = formatValue(value, type);
  if (!text) return null;
  const hash = Array.from(String(value)).reduce((sum, char) => (sum * 31 + char.charCodeAt(0)) % 9973, 7);
  const place = typeof value === "boolean" ? (value ? 1 : 5) : options?.includes(value) ? options.indexOf(value) : hash;
  const [backgroundColor, color] = BADGE_COLORS[place % BADGE_COLORS.length];
  return (
    <span style={{ display: "inline-block", padding: "2px 10px", borderRadius: "999px", fontSize: "0.9em",
                   fontWeight: 600, whiteSpace: "nowrap", backgroundColor, color }}>
      {text}
    </span>
  );
};

/** One value of a record as a table or a list shows it. */
export const FieldValue: React.FC<{ value: any; type?: string; format?: FieldFormat; options?: string[] }> = ({
  value, type, format, options,
}) => {
  const text = formatField(value, type, format);
  if (format === "badge") {
    return <Badge value={value} type={type} options={options} />;
  }
  const image = format === "image" ? imageSource(value) : undefined;
  if (image) {
    return <img src={image} alt="" loading="lazy"
                style={{ display: "block", height: "40px", maxWidth: "100%", borderRadius: "4px", objectFit: "cover" }} />;
  }
  const target = format === "link" ? linkTarget(value) : undefined;
  if (target) {
    return <a href={target} target="_blank" rel="noopener noreferrer"
              style={{ color: "var(--bsr-accent, var(--ds-primary, #2563eb))", textDecoration: "underline" }}>{text}</a>;
  }
  return <>{text}</>;
};
