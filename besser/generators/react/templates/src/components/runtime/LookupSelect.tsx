import React, { CSSProperties, useEffect, useState } from "react";
import { MultiSelectInput } from "../InputComponents";
import { DataMessage } from "./DataMessage";
import { useDataVersion } from "./dataVersion";
import { humanize } from "./humanize";
import { LookupTarget, fetchLookupOptions, lookupOptionLabel, lookupOptionValue } from "./lookup";
import { SearchSelect } from "./SearchSelect";

export interface LookupSelectProps extends LookupTarget {
  id?: string;
  // Name of the control in its form
  name: string;
  entity: string;
  required?: boolean;
  defaultValue?: string;
  className?: string;
  style?: CSSProperties;
}

/** The records of a related class as options, loaded again after every save. A load that fails keeps those it had;
    `message` says so, with a button to try again. */
const useLookupOptions = (target: LookupTarget & { entity: string }) => {
  const [options, setOptions] = useState<{ value: string; label: string }[]>([]);
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const dataVersion = useDataVersion();

  useEffect(() => {
    let current = true;
    fetchLookupOptions(target.entity)
      .then((rows) => {
        if (current) {
          setOptions(rows.map((row) => ({ value: lookupOptionValue(target, row), label: lookupOptionLabel(target, row) })));
          setFailed(false);
        }
      })
      .catch((err) => {
        console.error(`[LookupSelect] Error loading ${target.entity} options:`, err);
        if (current) setFailed(true);
      });
    return () => {
      current = false;
    };
  }, [target.entity, dataVersion, attempt]);

  const message = failed && (
    <DataMessage
      text={`Could not load the choices for ${humanize(target.entity).toLowerCase()}.`}
      onRetry={() => setAttempt((last) => last + 1)}
    />
  );
  return { options, failed, message };
};

/**
 * A form's dropdown of the records of a related class (e.g. the customer of a
 * new order). Its value is the chosen record's identifying attribute.
 */
export const LookupSelect: React.FC<LookupSelectProps> = ({
  id, name, required, defaultValue = "", className, style, ...target
}) => {
  const { options, message } = useLookupOptions(target);
  const [value, setValue] = useState(defaultValue);

  return (
    <>
      <SearchSelect
        id={id}
        name={name}
        required={required}
        value={value}
        onChange={setValue}
        options={options}
        className={className}
        style={style}
      />
      {message}
    </>
  );
};

export interface LookupMultiSelectProps extends LookupTarget {
  id?: string;
  name: string;
  entity: string;
  required?: boolean;
  defaultValue?: string[];
}

/** A form's choice of several records of a related class (the authors of a book). */
export const LookupMultiSelect: React.FC<LookupMultiSelectProps> = ({ id, name, required, defaultValue, ...target }) => {
  const { options, failed, message } = useLookupOptions(target);
  return (
    <>
      <MultiSelectInput
        id={id}
        name={name}
        required={required}
        defaultValue={defaultValue}
        options={options}
        emptyText={failed ? undefined : `There is no ${humanize(target.entity).toLowerCase()} to choose yet.`}
      />
      {message}
    </>
  );
};
