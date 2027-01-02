import React, { useEffect, useState } from "react";
import { API_BASE_URL } from "../../api/generated/client";
import { askApi, useApiSilent } from "./apiStatus";

/** Above every page while the app's API does not answer: a page without its data looks like one that has none. */
export const ApiNotice: React.FC = () => {
  const silent = useApiSilent();
  const [trying, setTrying] = useState(false);
  // When the button was last tried in vain, so that a click that changes nothing else is seen to do something
  const [triedAt, setTriedAt] = useState("");

  useEffect(() => {
    if (!silent) setTriedAt("");
  }, [silent]);

  if (!silent) return null;

  const tryAgain = async () => {
    setTrying(true);
    const answers = await askApi();
    setTrying(false);
    if (!answers) setTriedAt(new Date().toLocaleTimeString());
  };

  return (
    <div
      role="alert"
      className="bsr-runtime"
      style={{
        position: "sticky",
        top: 0,
        zIndex: 1000,
        display: "flex",
        flexWrap: "wrap",
        alignItems: "center",
        gap: "8px 16px",
        padding: "12px 16px",
        background: "var(--bsr-danger-surface, #fee2e2)",
        color: "var(--bsr-danger, #991b1b)",
        borderBottom: "1px solid var(--bsr-border, #fecaca)",
        fontSize: "14px",
        lineHeight: 1.4,
      }}
    >
      <div style={{ flex: "1 1 240px", minWidth: 0, overflowWrap: "anywhere" }}>
        <strong>The app's API does not answer.</strong>{" "}
        What this page shows can be missing or out of date. Is the API running at {API_BASE_URL}? The page loads as soon as
        it answers.{triedAt && ` Still no answer at ${triedAt}.`}
      </div>
      <button
        type="button"
        onClick={tryAgain}
        disabled={trying}
        style={{
          padding: "8px 16px",
          background: "var(--bsr-surface, #ffffff)",
          color: "var(--bsr-text, #1e293b)",
          border: "1px solid var(--bsr-border, #cbd5e1)",
          borderRadius: "4px",
          fontWeight: 600,
          cursor: trying ? "wait" : "pointer",
        }}
      >
        {trying ? "Trying..." : "Try again"}
      </button>
    </div>
  );
};
