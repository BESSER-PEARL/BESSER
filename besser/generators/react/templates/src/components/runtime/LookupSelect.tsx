import React, { CSSProperties, useEffect, useState } from "react";
import { MultiSelectInput } from "../InputComponents";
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

/** The records of a related class as options, loaded again after every save. */
const useLookupOptions = (target: LookupTarget & { entity: string }) => {
  const [options, setOptions] = useState<{ value: string; label: string }[]>([]);
  const dataVersion = useDataVersion();

  useEffect(() => {
    let current = true;
    fetchLookupOptions(target.entity)
      .then((rows) => {
        if (current) {
          setOptions(rows.map((row) => ({ value: lookupOptionValue(target, row), label: lookupOptionLabel(target, row) })));
        }
      })
      .catch((err) => {
        console.error(`[LookupSelect] Error loading ${target.entity} options:`, err);
        if (current) setOptions([]);
      });
    return () => {
      current = false;
    };
  }, [target.entity, dataVersion]);

  return options;
};

/**
 * A form's dropdown of the records of a related class (e.g. the customer of a
 * new order). Its value is the chosen record's identifying attribute.
 */
export const LookupSelect: React.FC<LookupSelectProps> = ({
  id, name, required, defaultValue = "", className, style, ...target
}) => {
  const options = useLookupOptions(target);
  const [value, setValue] = useState(defaultValue);

  return (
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
export const LookupMultiSelect: React.FC<LookupMultiSelectProps> = ({ id, name, required, defaultValue, ...target }) => (
  <MultiSelectInput
    id={id}
    name={name}
    required={required}
    defaultValue={defaultValue}
    options={useLookupOptions(target)}
    emptyText={`There is no ${humanize(target.entity).toLowerCase()} to choose yet.`}
  />
);
