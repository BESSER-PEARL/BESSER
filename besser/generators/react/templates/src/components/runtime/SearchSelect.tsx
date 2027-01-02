import React, { CSSProperties, useEffect, useId, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import "./SearchSelect.css";

export interface SelectOption {
  value: string;
  label: string;
}

export interface SearchSelectProps {
  id?: string;
  // Name of the control in its form
  name?: string;
  value: string;
  onChange: (value: string) => void;
  options: SelectOption[];
  required?: boolean;
  className?: string;
  style?: CSSProperties;
  "aria-required"?: boolean;
  "aria-invalid"?: boolean;
  "aria-describedby"?: string;
}

// A list with more choices than this gets a search
const SHORT_LIST = 10;
// Nothing chosen, as in the dropdowns of the page builder and on the canvas
const NONE = { value: "", label: "— Select —" };

/** A dropdown with one choice: the browser's own, or for a long list one that is searched by typing. */
export const SearchSelect: React.FC<SearchSelectProps> = (props) => {
  if (props.options.length > SHORT_LIST) return <LongSelect {...props} />;
  const { options, value, onChange, ...control } = props;
  return (
    <select {...control} value={value} onChange={(event) => onChange(event.target.value)}>
      <option value="">{NONE.label}</option>
      {/* Until its record is loaded, a chosen value must not be submitted as none */}
      {value && !options.some((option) => option.value === value) && <option value={value}>{value}</option>}
      {options.map((option) => <option key={option.value} value={option.value}>{option.label}</option>)}
    </select>
  );
};

const LongSelect: React.FC<SearchSelectProps> = ({
  name, value, onChange, options, className, ...control
}) => {
  const chosen = options.find((option) => option.value === value)?.label ?? value;
  // What is typed; null while the list is closed
  const [search, setSearch] = useState<string | null>(null);
  const [active, setActive] = useState(0);
  const [place, setPlace] = useState<CSSProperties>({});
  const inputRef = useRef<HTMLInputElement>(null);
  const listRef = useRef<HTMLUListElement>(null);
  const listId = useId();
  const open = search !== null;
  const shown = useMemo(() => {
    const text = (search ?? "").trim().toLowerCase();
    return text ? options.filter(({ label }) => label.toLowerCase().includes(text)) : [NONE, ...options];
  }, [options, search]);

  const openList = () => {
    if (open) return;
    setSearch("");
    setActive(Math.max(0, options.findIndex((option) => option.value === value) + 1));
  };
  const choose = (option?: SelectOption) => {
    if (option) onChange(option.value);
    setSearch(null);
  };

  // The list is drawn over the page: a dialog or a card would cut it off
  useEffect(() => {
    if (!open) return;
    const follow = () => {
      const box = inputRef.current!.getBoundingClientRect();
      const below = window.innerHeight - box.bottom;
      const upwards = below < 200 && box.top > below;
      setPlace({
        left: box.left, width: box.width, maxHeight: Math.min(280, (upwards ? box.top : below) - 12),
        ...(upwards ? { bottom: window.innerHeight - box.top + 4 } : { top: box.bottom + 4 }),
      });
    };
    follow();
    window.addEventListener("scroll", follow, true);
    window.addEventListener("resize", follow);
    return () => {
      window.removeEventListener("scroll", follow, true);
      window.removeEventListener("resize", follow);
    };
  }, [open]);

  useEffect(() => {
    listRef.current?.children[active]?.scrollIntoView({ block: "nearest" });
  }, [active, place]);

  const handleKey = (event: React.KeyboardEvent) => {
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      if (!open) openList();
      else setActive(Math.min(shown.length - 1, Math.max(0, active + (event.key === "ArrowDown" ? 1 : -1))));
    } else if (open && event.key === "Enter") {
      event.preventDefault();
      choose(shown[active]);
    } else if (open && event.key === "Escape") {
      // It closes the list, not the dialog around it
      event.stopPropagation();
      choose();
    }
  };

  return (
    <>
      <input
        {...control}
        ref={inputRef}
        type="text"
        role="combobox"
        autoComplete="off"
        aria-expanded={open}
        aria-controls={listId}
        aria-activedescendant={open && shown[active] ? `${listId}-${active}` : undefined}
        className={`search-select ${className ?? ""}`.trim()}
        value={search ?? chosen}
        placeholder={open ? "Type to search" : NONE.label}
        onChange={(event) => {
          setSearch(event.target.value);
          setActive(0);
        }}
        onClick={openList}
        onKeyDown={handleKey}
        onBlur={() => choose()}
      />
      {name && <input type="hidden" name={name} value={value} />}
      {open && createPortal(
        // Pressing the mouse on it leaves the focus, and so the list, where it is
        <ul id={listId} ref={listRef} role="listbox" className="search-select-list bsr-runtime" style={place}
            onMouseDown={(event) => event.preventDefault()} onClick={(event) => event.stopPropagation()}>
          {shown.map((option, index) => (
            <li
              key={option.value}
              id={`${listId}-${index}`}
              role="option"
              aria-selected={option.value === value}
              data-active={index === active || undefined}
              onMouseMove={() => setActive(index)}
              onClick={() => choose(option)}
            >
              {option.label}
            </li>
          ))}
          {shown.length === 0 && <li className="search-select-none">Nothing found</li>}
        </ul>,
        document.body
      )}
    </>
  );
};
