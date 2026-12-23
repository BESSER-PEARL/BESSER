import React from "react";

/** Shown in place of data that could not be loaded, with a button that asks for it again. */
export const LoadError: React.FC<{ onRetry: () => void }> = ({ onRetry }) => (
  <div role="alert" style={{ padding: "24px", textAlign: "center", color: "var(--ds-muted, #64748b)" }}>
    <p style={{ margin: "0 0 12px" }}>The data could not be loaded.</p>
    <button type="button" onClick={onRetry}
            style={{ padding: "8px 16px", border: "1px solid var(--ds-border, #cbd5e1)", borderRadius: "6px",
                     background: "var(--ds-surface, #ffffff)", color: "inherit", fontWeight: 600, cursor: "pointer" }}>
      Try again
    </button>
  </div>
);
