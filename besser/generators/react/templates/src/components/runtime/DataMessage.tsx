import React from "react";

export const LOADING_TEXT = "Loading data…";
export const EMPTY_TEXT = "No data yet";
export const FAILED_TEXT = "Could not load data";
export const UNBOUND_TEXT = "No data source connected";

/** What a component that shows data says instead of its data, with a button to load it again. */
export const DataMessage: React.FC<{ text: string; onRetry?: () => void }> = ({ text, onRetry }) => (
  <div
    role={onRetry ? "alert" : "status"}
    style={{ padding: "8px 0", fontSize: "14px", color: "var(--ds-muted, var(--bsr-muted, #64748b))" }}
  >
    {text}
    {onRetry && (
      <button
        type="button"
        onClick={onRetry}
        style={{
          marginLeft: "12px",
          padding: "4px 12px",
          fontSize: "14px",
          cursor: "pointer",
          color: "var(--ds-text, var(--bsr-text, #1e293b))",
          background: "var(--ds-surface, var(--bsr-surface, #ffffff))",
          border: "1px solid var(--ds-border, var(--bsr-border, #cbd5e1))",
          borderRadius: "6px",
        }}
      >
        Retry
      </button>
    )}
  </div>
);
