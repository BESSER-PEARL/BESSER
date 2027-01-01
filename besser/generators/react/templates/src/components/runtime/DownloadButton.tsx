import React, { CSSProperties, useState } from "react";
import axios from "axios";
import { API_BASE_URL } from "../../api/generated/client";
import { errorText } from "./errorText";

export interface DownloadButtonProps {
  id?: string;
  label?: string;
  /** Shown instead of the label, such as an icon. */
  children?: React.ReactNode;
  /** The address of the API that answers the file: /invoice/export/ is saved as invoice_export.csv. */
  path: string;
  className?: string;
  style?: CSSProperties;
}

/** Saves what an address of the API answers. A plain link would leave out the session of a signed-in person. */
export const DownloadButton: React.FC<DownloadButtonProps> = ({ id, label, children, path, className, style }) => {
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<string | null>(null);

  const download = async () => {
    setBusy(true);
    setMessage(null);
    try {
      const { data } = await axios.get(API_BASE_URL + path, { responseType: "blob" });
      const link = document.createElement("a");
      link.href = URL.createObjectURL(data);
      link.download = `${path.split("/").filter(Boolean).join("_")}${data.type.includes("csv") ? ".csv" : ".json"}`;
      link.click();
      URL.revokeObjectURL(link.href);
    } catch (error) {
      setMessage(errorText(error));
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <button id={id} type="button" className={className} style={style} disabled={busy} onClick={download}>
        {children || label}
      </button>
      {message && <span role="alert">{message}</span>}
    </>
  );
};
