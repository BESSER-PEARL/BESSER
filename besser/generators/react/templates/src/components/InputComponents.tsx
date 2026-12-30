import React, { useEffect, useState, useRef } from "react";

// ─── Alert ────────────────────────────────────────────────────────────────────

const _ALERT_COLORS: Record<string, { bg: string; border: string; text: string; icon: string }> = {
  info:    { bg: "var(--bsr-info-surface, #eff6ff)", border: "var(--bsr-border, #bfdbfe)", text: "var(--bsr-accent, #1e40af)", icon: "ℹ" },
  success: { bg: "var(--bsr-ok-surface, #f0fdf4)", border: "var(--bsr-border, #bbf7d0)", text: "var(--bsr-ok, #166534)", icon: "✓" },
  warning: { bg: "var(--bsr-warn-surface, #fffbeb)", border: "var(--bsr-border, #fde68a)", text: "var(--bsr-warn, #92400e)", icon: "⚠" },
  error:   { bg: "var(--bsr-danger-surface, #fef2f2)", border: "var(--bsr-border, #fecaca)", text: "var(--bsr-danger, #991b1b)", icon: "✕" },
};

export interface AlertBlockProps {
  id?: string;
  className?: string;
  style?: React.CSSProperties;
  severity?: "info" | "success" | "warning" | "error";
  title?: string;
  content?: string;
  dismissible?: boolean;
}

export function AlertBlock({
  id, className, style, severity = "info", title, content, dismissible,
}: AlertBlockProps) {
  const [dismissed, setDismissed] = useState(false);
  if (dismissed) return null;
  const colors = _ALERT_COLORS[severity] ?? _ALERT_COLORS.info;
  return (
    <div
      id={id}
      className={className}
      role="alert"
      style={{
        display: "flex", flexDirection: "row", alignItems: "flex-start", gap: "10px",
        padding: "10px 14px", borderRadius: "6px",
        border: `1px solid ${colors.border}`,
        background: colors.bg, color: colors.text, fontSize: "0.88em",
        marginBottom: "12px",
        ...style,
      }}
    >
      <span style={{ fontWeight: 700, flexShrink: 0 }}>{colors.icon}</span>
      <div style={{ flex: 1 }}>
        {title && <div style={{ fontWeight: 600, marginBottom: 2 }}>{title}</div>}
        <div>{content}</div>
      </div>
      {dismissible && (
        <button
          type="button"
          onClick={() => setDismissed(true)}
          style={{ background: "none", border: "none", cursor: "pointer", color: colors.text, padding: 0, lineHeight: 1 }}
          aria-label="Dismiss"
        >×</button>
      )}
    </div>
  );
}

// ─── What the browser checks and submits for a control drawn with buttons ────────

// The value of the control; empty when nothing is chosen, which a required control refuses
function SubmittedValue({ name, value, required }: { name?: string; value: string; required?: boolean }) {
  return (
    <input
      type="text"
      name={name}
      value={value}
      required={required}
      readOnly={!required}
      tabIndex={-1}
      aria-hidden="true"
      onChange={() => undefined}
      style={{ position: "absolute", bottom: 0, left: 0, width: "1px", height: "1px", padding: 0, border: 0, opacity: 0, pointerEvents: "none" }}
    />
  );
}

// ─── Toggle ───────────────────────────────────────────────────────────────────

export interface ToggleInputProps {
  id?: string;
  name?: string;
  label?: string;
  defaultChecked?: boolean;
  disabled?: boolean;
  required?: boolean;
}

export function ToggleInput({
  id, name, label, defaultChecked = false, disabled, required,
}: ToggleInputProps) {
  const [checked, setChecked] = useState(defaultChecked);
  return (
    <div style={{ display: "flex" }}>
      <label style={{ display: "inline-flex", alignItems: "center", gap: "8px", cursor: disabled ? "default" : "pointer", userSelect: "none" }}>
        {label && (
          <span style={{ fontSize: "0.875em", fontWeight: 500, color: "var(--ds-text, var(--bsr-text, #374151))" }}>{label}</span>
        )}
        <span style={{ position: "relative", display: "inline-block", width: "44px", height: "24px", flexShrink: 0 }}>
          <input
            type="checkbox"
            id={id}
            name={name}
            checked={checked}
            disabled={disabled}
            required={required}
            style={{ opacity: 0, position: "absolute", inset: "-10px 0", width: "44px", height: "44px", margin: 0 }}
            onChange={(e) => setChecked(e.target.checked)}
          />
          <span style={{ position: "absolute", inset: 0, background: checked ? "var(--ds-primary, var(--bsr-primary, #2563eb))" : "var(--bsr-border, #cbd5e1)", borderRadius: "24px", transition: "background 0.2s", pointerEvents: "none" }} />
          <span style={{ position: "absolute", top: "3px", left: checked ? "23px" : "3px", width: "18px", height: "18px", borderRadius: "50%", background: "#fff", transition: "left 0.2s", boxShadow: "0 1px 3px rgba(0,0,0,0.2)", pointerEvents: "none" }} />
        </span>
      </label>
    </div>
  );
}

// ─── Slider ───────────────────────────────────────────────────────────────────

export interface SliderInputProps {
  id?: string;
  name?: string;
  min?: number;
  max?: number;
  step?: number;
  // null: the record has no value, and the slider submits none until it is moved
  defaultValue?: number | null;
  disabled?: boolean;
}

export function SliderInput({
  id, name, min = 0, max = 100, step = 1, defaultValue, disabled,
}: SliderInputProps) {
  const [value, setValue] = useState(defaultValue === undefined ? min : defaultValue);
  return (
    <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
      <input
        type="range"
        id={id}
        min={min}
        max={max}
        step={step}
        value={value ?? min}
        disabled={disabled}
        style={{ flex: 1 }}
        onChange={(e) => setValue(Number(e.target.value))}
      />
      <input type="hidden" name={name} value={value ?? ""} disabled={disabled} />
      <span style={{ minWidth: "2.5em", textAlign: "right", fontSize: "0.875em", color: "var(--ds-text, var(--bsr-text, #374151))" }}>
        {value ?? "–"}
      </span>
    </div>
  );
}

// ─── Rating ───────────────────────────────────────────────────────────────────

export interface RatingInputProps {
  id?: string;
  name?: string;
  maxStars?: number;
  defaultValue?: number;
  disabled?: boolean;
  required?: boolean;
}

export function RatingInput({
  id, name, maxStars = 5, defaultValue = 0, disabled, required,
}: RatingInputProps) {
  const [rating, setRating] = useState(defaultValue);
  const [hover, setHover] = useState(0);
  return (
    <div id={id} style={{ display: "flex", gap: "2px", position: "relative" }}>
      <SubmittedValue name={name} value={rating ? String(rating) : ""} required={required} />
      {Array.from({ length: maxStars }, (_, i) => i + 1).map((star) => (
        <button
          key={star}
          type="button"
          aria-label={`${star} star${star !== 1 ? "s" : ""}`}
          style={{
            background: "none", border: "none", padding: "0 2px",
            cursor: disabled ? "default" : "pointer", fontSize: "1.5em",
            color: star <= (hover || rating) ? "#f59e0b" : "var(--bsr-muted, #d1d5db)",
            transition: "color 0.1s",
          }}
          disabled={disabled}
          onClick={() => setRating(star === rating ? 0 : star)}
          onMouseEnter={() => !disabled && setHover(star)}
          onMouseLeave={() => setHover(0)}
        >★</button>
      ))}
    </div>
  );
}

// ─── Tags ─────────────────────────────────────────────────────────────────────

export interface TagsInputProps {
  id?: string;
  name?: string;
  placeholder?: string;
  // The stored values of a record, or one text ("a, b")
  defaultValue?: string | string[];
  disabled?: boolean;
  required?: boolean;
}

export function TagsInput({
  id, name, placeholder = "Add tags…", defaultValue = "", disabled, required,
}: TagsInputProps) {
  const [tags, setTags] = useState<string[]>(() => (
    Array.isArray(defaultValue) ? defaultValue : defaultValue.split(",").map((tag) => tag.trim()).filter(Boolean)));
  const [inputValue, setInputValue] = useState("");

  const addTag = (raw: string) => {
    const tag = raw.trim();
    if (tag && !tags.includes(tag)) setTags((prev) => [...prev, tag]);
    setInputValue("");
  };

  const removeTag = (tag: string) => setTags((prev) => prev.filter((t) => t !== tag));

  return (
    <div
      id={id}
      style={{
        display: "flex", flexWrap: "wrap", alignItems: "center", gap: "4px",
        padding: "4px 8px", border: "1px solid var(--ds-border, var(--bsr-border, #cbd5e1))", borderRadius: "var(--ds-radius, 4px)", minHeight: "38px",
      }}
    >
      {tags.map((tag) => (
        <span
          key={tag}
          style={{
            display: "inline-flex", alignItems: "center", gap: "4px",
            padding: "2px 8px", background: "var(--ds-background, var(--bsr-info-surface, #eff6ff))", color: "var(--bsr-accent, var(--ds-primary, #1d4ed8))",
            borderRadius: "12px", fontSize: "0.82em",
          }}
        >
          {tag}
          <button
            type="button"
            onClick={() => removeTag(tag)}
            style={{ background: "none", border: "none", cursor: "pointer", color: "inherit", padding: 0, lineHeight: 1 }}
          >×</button>
        </span>
      ))}
      <input type="hidden" name={name} value={tags.join(", ")} />
      <input
        type="text"
        value={inputValue}
        placeholder={tags.length === 0 ? placeholder : undefined}
        disabled={disabled}
        required={required && tags.length === 0}
        style={{
          border: "none", outline: "none", fontFamily: "inherit",
          fontSize: "inherit", flex: "1 1 80px", minWidth: "80px", padding: "2px 0",
        }}
        onChange={(e) => setInputValue(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === ",") { e.preventDefault(); addTag(inputValue); }
          if (e.key === "Backspace" && !inputValue && tags.length) removeTag(tags[tags.length - 1]);
        }}
        onBlur={() => { if (inputValue) addTag(inputValue); }}
      />
    </div>
  );
}

// ─── OTP ──────────────────────────────────────────────────────────────────────

export interface OTPInputProps {
  id?: string;
  name?: string;
  length?: number;
  disabled?: boolean;
}

export function OTPInput({ id, name, length = 6, disabled }: OTPInputProps) {
  const safeLength = Math.max(2, Math.min(8, length));
  const [values, setValues] = useState<string[]>(() => Array(safeLength).fill(""));
  const refs = useRef<Array<HTMLInputElement | null>>(Array(safeLength).fill(null));

  const handleChange = (index: number, raw: string) => {
    const digit = raw.replace(/\D/g, "").slice(-1);
    const next = [...values];
    next[index] = digit;
    setValues(next);
    if (digit && index < safeLength - 1) refs.current[index + 1]?.focus();
  };

  const handleKeyDown = (index: number, e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Backspace" && !values[index] && index > 0) refs.current[index - 1]?.focus();
  };

  return (
    <div id={id} style={{ display: "flex", flexWrap: "wrap", gap: "8px" }}>
      <input type="hidden" name={name} value={values.join("")} />
      {values.map((v, i) => (
        <input
          key={i}
          ref={(r) => { refs.current[i] = r; }}
          type="text"
          inputMode="numeric"
          maxLength={1}
          value={v}
          disabled={disabled}
          onChange={(e) => handleChange(i, e.target.value)}
          onKeyDown={(e) => handleKeyDown(i, e)}
          style={{
            width: "40px", height: "44px", textAlign: "center",
            border: "1px solid var(--ds-border, var(--bsr-border, #cbd5e1))", borderRadius: "var(--ds-radius, 6px)",
            fontSize: "1.25em", fontFamily: "inherit",
          }}
        />
      ))}
    </div>
  );
}

// ─── DateRange ────────────────────────────────────────────────────────────────

export interface DateRangeInputProps {
  id?: string;
  name?: string;
  disabled?: boolean;
  required?: boolean;
}

export function DateRangeInput({ id, name, disabled, required }: DateRangeInputProps) {
  const [from, setFrom] = useState("");
  const [to, setTo] = useState("");
  const dateStyle: React.CSSProperties = {
    padding: "6px 10px", border: "1px solid var(--ds-border, var(--bsr-border, #cbd5e1))", borderRadius: "var(--ds-radius, 4px)", fontFamily: "inherit",
  };
  return (
    <div id={id} style={{ display: "flex", alignItems: "center", gap: "8px", flexWrap: "wrap" }}>
      <input
        type="date"
        name={name ? `${name}_from` : undefined}
        value={from}
        max={to || undefined}
        disabled={disabled}
        required={required}
        style={dateStyle}
        onChange={(e) => setFrom(e.target.value)}
      />
      <span style={{ color: "var(--ds-muted, var(--bsr-muted, color-mix(in srgb, currentColor 70%, transparent)))", fontSize: "0.9em" }}>to</span>
      <input
        type="date"
        name={name ? `${name}_to` : undefined}
        value={to}
        min={from || undefined}
        disabled={disabled}
        required={required}
        style={dateStyle}
        onChange={(e) => setTo(e.target.value)}
      />
    </div>
  );
}

// ─── MultiSelect ──────────────────────────────────────────────────────────────

// The background of a chosen value: the main colour, thinned over the colour of the fields
const CHOSEN = "color-mix(in srgb, var(--ds-primary, var(--bsr-primary, #2563eb)) 15%, var(--ds-surface, var(--bsr-surface, #fff)))";

export interface MultiSelectOption {
  label: string;
  value: string;
}

export interface MultiSelectInputProps {
  id?: string;
  name?: string;
  options?: MultiSelectOption[];
  defaultValue?: string[];
  disabled?: boolean;
  required?: boolean;
  // Shown when there is nothing to choose
  emptyText?: string;
}

export function MultiSelectInput({
  id, name, options = [], defaultValue = [], disabled, required, emptyText,
}: MultiSelectInputProps) {
  const [selected, setSelected] = useState<string[]>(defaultValue);

  const toggle = (value: string) => {
    if (disabled) return;
    setSelected((prev) =>
      prev.includes(value) ? prev.filter((v) => v !== value) : [...prev, value]
    );
  };

  return (
    <div id={id} style={{ display: "flex", flexDirection: "column", gap: "6px", position: "relative" }}>
      {selected.length > 0 && (
        <div style={{ display: "flex", flexWrap: "wrap", gap: "4px" }}>
          {selected.map((val) => {
            const opt = options.find((o) => o.value === val);
            return (
              <span
                key={val}
                style={{
                  display: "inline-flex", alignItems: "center", gap: "4px",
                  padding: "2px 8px", background: CHOSEN, color: "var(--ds-text, var(--bsr-text, #1d4ed8))",
                  borderRadius: "12px", fontSize: "0.82em",
                }}
              >
                {opt?.label ?? val}
                <button
                  type="button"
                  onClick={() => toggle(val)}
                  disabled={disabled}
                  style={{ background: "none", border: "none", cursor: "pointer", color: "inherit", padding: 0, lineHeight: 1 }}
                >×</button>
              </span>
            );
          })}
        </div>
      )}
      <div style={{ border: "1px solid var(--ds-border, var(--bsr-border, #cbd5e1))", borderRadius: "var(--ds-radius, 4px)", maxHeight: "170px", overflowY: "auto" }}>
        {options.length === 0 && emptyText && (
          <div style={{ padding: "6px 10px", color: "var(--ds-muted, var(--bsr-muted, #64748b))" }}>{emptyText}</div>
        )}
        {options.map((o, i) => {
          const isSelected = selected.includes(o.value);
          return (
            <button
              key={i}
              type="button"
              aria-pressed={isSelected}
              disabled={disabled}
              onClick={() => toggle(o.value)}
              style={{
                width: "100%", border: 0, borderRadius: 0, font: "inherit", textAlign: "left",
                padding: "6px 10px",
                minHeight: "var(--bsr-tap, auto)",
                cursor: disabled ? "default" : "pointer",
                background: isSelected ? CHOSEN : i % 2 === 0 ? "var(--ds-surface, var(--bsr-surface, #fff))" : "var(--ds-background, var(--bsr-raised, #f8fafc))",
                color: "var(--ds-text, var(--bsr-text, #374151))",
                fontWeight: isSelected ? 500 : 400,
                borderBottom: i < options.length - 1 ? "1px solid var(--ds-border, var(--bsr-border, #e2e8f0))" : "none",
                userSelect: "none" as const,
                display: "flex", justifyContent: "space-between", alignItems: "center",
              }}
            >
              <span>{o.label}</span>
              {isSelected && <span style={{ color: "var(--bsr-accent, var(--ds-primary, #2563eb))", fontWeight: 700 }}>✓</span>}
            </button>
          );
        })}
      </div>
      {/* hidden inputs for form submission */}
      {selected.map((val) => (
        <input key={val} type="hidden" name={name} value={val} />
      ))}
      {required && <SubmittedValue value={selected.join(",")} required />}
    </div>
  );
}

// ─── Checkbox group ───────────────────────────────────────────────────────────

/** Checkboxes of which at least one has to be ticked: a browser can only ask for each box by itself. */
export function RequiredGroup({ id, style, children }: { id?: string; style?: React.CSSProperties; children: React.ReactNode }) {
  const box = useRef<HTMLDivElement>(null);
  const [ticked, setTicked] = useState("");
  const read = () => setTicked(box.current?.querySelector("input:checked") ? "yes" : "");
  useEffect(read, []);
  return (
    <div id={id} ref={box} style={{ position: "relative", ...style }} onChange={read}>
      {children}
      <SubmittedValue value={ticked} required />
    </div>
  );
}

// ─── Color ────────────────────────────────────────────────────────────────────

export interface ColorInputProps {
  id?: string;
  name?: string;
  defaultValue?: string;
  disabled?: boolean;
  required?: boolean;
  className?: string;
  style?: React.CSSProperties;
}

/** A colour picker always shows a colour: an optional one is submitted only once it is chosen. */
export function ColorInput({ id, name, defaultValue, disabled, required, className, style }: ColorInputProps) {
  const [color, setColor] = useState(defaultValue || (required ? "#000000" : ""));
  return (
    <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
      <input
        type="color"
        id={id}
        value={color || "#000000"}
        disabled={disabled}
        className={className}
        style={{ width: "48px", height: "36px", padding: "2px", border: "1px solid var(--ds-border, var(--bsr-border, #cbd5e1))", borderRadius: "4px", cursor: "pointer", ...style }}
        onChange={(e) => setColor(e.target.value)}
      />
      <input type="hidden" name={name} value={color} />
      {!required && (color ? (
        <button
          type="button"
          disabled={disabled}
          onClick={() => setColor("")}
          style={{ padding: "4px 10px", background: "none", border: "1px solid var(--ds-border, var(--bsr-border, #cbd5e1))", borderRadius: "4px", cursor: "pointer" }}
        >Clear</button>
      ) : (
        <span style={{ fontSize: "0.875em", color: "var(--ds-muted, var(--bsr-muted, #64748b))" }}>No colour chosen</span>
      ))}
    </div>
  );
}
