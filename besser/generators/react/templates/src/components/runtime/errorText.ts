import { humanize } from "./humanize";

const TRY_AGAIN = "Something went wrong on the server. Please try again in a moment.";
const NOT_REACHED = "The server cannot be reached. Check your connection and try again.";
const REFUSED = "This cannot be saved. Please check what you entered.";

const name = (cls: string): string => humanize(cls).toLowerCase();
const a = (cls: string): string => `${/^[aeiou]/i.test(cls) ? "an" : "a"} ${name(cls)}`;
const needs = (cls: string, min: string, end: string): string =>
  (min === "1" ? `${a(cls)} has to keep its ${name(end)}` : `${a(cls)} has to keep at least ${min} ${name(end)}`);
const sentence = (text: string): string => {
  const trimmed = text.trim();
  return `${trimmed.charAt(0).toUpperCase()}${trimmed.slice(1)}${/[.!?]$/.test(trimmed) ? "" : "."}`;
};

// What the server answers in the words of the model, with ids, rules and column names, in those of the app
const SENTENCES: [RegExp, (...parts: string[]) => string][] = [
  [/^Several (\w+) records have the /, (cls) => `Several records have this address. Open the ${name(cls)} from its list again.`],
  [/^(\w+) .* breaks the rule (\w+): /, (_, rule) => `This is not allowed: "${humanize(rule)}".`],
  [/^Cannot delete (?:this )?(\w+).*?: (?:.*, and )?(\w+) \S+ requires at least (\d+) (\w+)$/,
    (cls, other, min, end) => `This ${name(cls)} cannot be deleted: ${needs(other, min, end)}.`],
  [/^(\w+) \S+ requires at least (\d+) (\w+)$/, (cls, min, end) => needs(cls, min, end)],
  [/^(\w+) .+ requires a (\w+): reassign it/, (cls, end) => `${a(cls)} cannot be without its ${name(end)}: give it another one instead`],
  [/^At least (\d+) (\w+)\(s\) required$/, (min, cls) => (min === "1" ? `Choose ${a(cls)}` : `Choose at least ${min}: ${name(cls)}`)],
  [/^(\w+) ID is required$/, (cls) => `Choose ${a(cls)}`],
  [/^Relationship already exists$/, () => "These two are linked already"],
  [/^Relationship not found$/, () => "These two are not linked any more"],
  [/^(\w+)(?: with ID .+)? not found$/i, (cls) => `This ${name(cls)} does not exist any more`],
  [/^(?:A )?(\w+) with this (\w+) (?:already exists|exists already)$/, (cls, field) => `There is already ${a(cls)} with this ${name(field)}`],
  [/^A record with the same values already exists$/, () => "There is already a record with the same values"],
  [/^The record refers to a record that does not exist/, () => "Another record still uses this one, or one you chose does not exist any more"],
];

// A name of the model in any script: \w knows only the Latin letters without accents
const anyScript = (pattern: RegExp): RegExp =>
  new RegExp(pattern.source.replace(/\\w/g, "[\\p{L}\\p{M}\\p{N}_]"), `${pattern.flags}u`);

const readable = (detail: string, status: number): string => {
  for (const [pattern, say] of SENTENCES) {
    const match = anyScript(pattern).exec(detail);
    if (match) return sentence(say(...match.slice(1)));
  }
  // Only a conflict (409) carries words of the database; a method refuses in its own
  return status === 409 && /constraint/i.test(detail) ? REFUSED : sentence(detail);
};

const COMPARISONS: Record<string, string> = {
  ">": "more than", ">=": "at least", "<": "less than", "<=": "at most", "==": "", "!=": "something other than",
};

/** A rule of the model that the value breaks, as the generated validators word it: "pages must be >= 10". */
const brokenRule = (msg: string): string => {
  const text = msg.replace(/^Value error, /, "");
  const named = /^Constraint '(\w+)' violated: /.exec(text);
  if (named) return `this is not allowed: "${humanize(named[1])}"`;
  const compared = /^\w+ must be ([<>=!]=?) (\S+)$/.exec(text);
  return compared ? `must be ${COMPARISONS[compared[1]]} ${compared[2]}`.replace("  ", " ") : text;
};

/** What is wrong with one field, from an item of FastAPI's answer to invalid input (422). */
const fieldProblem = ({ type = "", msg = "", input, ctx = {} }: any): string => {
  if (type === "missing" || input === null || /must not be empty/.test(msg)) return "please fill this in";
  if (type === "value_error") return brokenRule(msg);
  if (/^(int|float|decimal)_(parsing|type|from_float)/.test(type)) return type.startsWith("int") ? "enter a whole number" : "enter a number";
  if (/^datetime_/.test(type)) return "enter a date and a time";
  if (/^(date|time)_/.test(type)) return `enter a ${type.split("_")[0]}`;
  if (type === "enum" || type === "literal_error") return "choose one of the values offered";
  const limits: Record<string, string> = {
    greater_than_equal: `enter ${ctx.ge} or more`,
    greater_than: `enter more than ${ctx.gt}`,
    less_than_equal: `enter ${ctx.le} or less`,
    less_than: `enter less than ${ctx.lt}`,
    string_too_short: `enter at least ${ctx.min_length} characters`,
    string_too_long: `enter at most ${ctx.max_length} characters`,
    too_short: `choose at least ${ctx.min_length}`,
  };
  return limits[type] ?? "this value cannot be used";
};

/**
 * A failed request (an ApiError, or what axios throws) as a sentence for the person using the app. The full answer
 * belongs in the console. `labels` are the names of the fields as the form shows them.
 */
export const errorText = (err: any, labels: Record<string, string | undefined> = {}): string => {
  const status: number = err?.response?.status ?? err?.status ?? 0;
  if (!status) return NOT_REACHED;
  // The method is modeled without an implementation; the server's text addresses developers
  if (status === 501) return "This action is not available yet.";
  if (status === 500) return TRY_AGAIN;
  const body = err.response ? err.response.data : err.body;
  const detail = body?.detail ?? body?.message;
  if (Array.isArray(detail)) {
    const problems = detail.map((item: any) => {
      // ["body", "events", 0, "booked_at"]: the last name says which field; a rule over several fields names none
      const field = (item.loc ?? []).slice(1).reverse().find((part: unknown) => typeof part === "string");
      const problem = fieldProblem(item);
      return field ? `${labels[field] ?? humanize(field)}: ${problem}` : problem;
    });
    return Array.from(new Set(problems.map(sentence))).join(" ") || REFUSED;
  }
  const text = typeof detail === "object" ? detail?.message : detail;
  return typeof text === "string" && text ? readable(text, status) : REFUSED;
};
