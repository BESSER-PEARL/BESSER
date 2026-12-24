// The value of a formula column, such as "price * quantity": numbers, attributes of the record, + - * /
// and brackets. It is read here, never run as code.
const TOKEN = /\s*(\d+(?:\.\d+)?|\.\d+|[\p{L}_][\p{L}\p{N}_]*|[-+*/()])/uy;

const tokensByFormula = new Map<string, string[] | null>();

// The parts of a formula, or null when it holds a character that has no meaning in one.
const tokensOf = (formula: string): string[] | null => {
  const known = tokensByFormula.get(formula);
  if (known !== undefined) return known;
  const text = formula.trim();
  const tokens: string[] = [];
  TOKEN.lastIndex = 0;
  let end = 0;
  while (end < text.length) {
    const match = TOKEN.exec(text);
    if (!match) break;
    tokens.push(match[1]);
    end = TOKEN.lastIndex;
  }
  const result = end < text.length || tokens.length === 0 ? null : tokens;
  tokensByFormula.set(formula, result);
  return result;
};

const toOperand = (value: any): number =>
  typeof value === "number" ? value : typeof value === "string" && value.trim() !== "" ? Number(value) : NaN;

/** The number a formula gives for a record; null when a value is missing or the formula cannot be read. */
export const evaluateFormula = (formula: string, record: any): number | null => {
  const tokens = tokensOf(formula);
  if (!tokens) return null;
  let position = 0;

  const operand = (): number => {
    const token = tokens[position++];
    if (token === undefined) return NaN;
    if (token === "-") return -operand();
    if (token === "+") return operand();
    if (token === "(") {
      const value = sum();
      return tokens[position++] === ")" ? value : NaN;
    }
    if (/^[\d.]/.test(token)) return Number(token);
    return /^[\p{L}_]/u.test(token) ? toOperand(record?.[token]) : NaN;
  };
  const product = (): number => {
    let value = operand();
    while (tokens[position] === "*" || tokens[position] === "/") {
      value = tokens[position++] === "*" ? value * operand() : value / operand();
    }
    return value;
  };
  const sum = (): number => {
    let value = product();
    while (tokens[position] === "+" || tokens[position] === "-") {
      value = tokens[position++] === "+" ? value + product() : value - product();
    }
    return value;
  };

  const value = sum();
  // Twelve digits: 0.1 + 0.2 is 0.3
  return position === tokens.length && Number.isFinite(value) ? Number(value.toPrecision(12)) : null;
};
