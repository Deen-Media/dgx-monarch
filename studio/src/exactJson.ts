/**
 * JSON that keeps whole numbers above 2**53 - 1 exact. JSON.parse reads every number as a double,
 * which holds whole numbers exactly only up to Number.MAX_SAFE_INTEGER, while ComfyUI seeds reach
 * 2**64 - 1. The companion writes each record with Python's json module, so the text of a record
 * holds every digit; parsing it here keeps them, as a BigInt.
 */

/** A whole number above 2**53 - 1 read as a double, which has already lost digits. */
export function roundedNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isInteger(value) && !Number.isSafeInteger(value);
}

/**
 * From here up a browser writes a number in exponent form (`1e+21`), which reads back as the
 * same float. Below it a browser writes a whole float as its digits, as an integer.
 */
const EXPONENT = 1e21;
/**
 * A rounded whole number a writer would put out as digits the record never held. A float of
 * 1e21 or more is not one: it is written in exponent form and reads back the same.
 */
export const lostDigits = (value: unknown): value is number =>
  roundedNumber(value) && Math.abs(value) < EXPONENT;
/** Where a number sits, for a refusal. */
const place = (path: string[]) => path.join('.') || 'the value';

/**
 * Parse JSON text as JSON.parse does, except for whole numbers beyond 2**53 - 1. An integer
 * literal reads as a BigInt with every digit it has. A literal with a fraction or an exponent is
 * a float by its own text: below 1e21 it reads as the BigInt of its double, which is written as
 * the digits a browser writes for it, and from 1e21 up it stays the double, which is written in
 * exponent form as a browser writes it. A whole Number between 2**53 and 1e21 therefore only
 * comes from a parse that rounded it. Text JSON.parse refuses is refused with the same error.
 * Integer tokens are limited to 4,300 digits, as in the companion's default Python reader.
 */
export function parseExactJSON(text: string): unknown {
  return exact(text, 'record');
}

/** Read untrusted files without letting an overflowing exponent become null. */
export function readExactFile(text: string): unknown {
  return exact(text, 'file');
}

/** A validated float in a portable library. Python distinguishes 1.0 from 1 and
 * writes a large value compactly as 1e+20. Only writeBody preserves these tokens.
 */
class LibraryFloat {
  readonly literal: string;
  constructor(literal: string) {
    this.literal = literal;
  }
  toJSON(): never {
    throw new TypeError('Use the library writer to preserve the floating-point value.');
  }
}

export function readLibraryJSON(text: string): unknown {
  return exact(text, 'library');
}

/** Compare decimal spellings without padding a mantissa to an untrusted exponent.
 * The caller already knows the sign is unchanged unless the value became zero.
 */
function decimal(text: string): string {
  const [mantissa, exponent = '0'] = text.replace(/^-/, '').split(/[Ee]/);
  const [whole, fraction = ''] = mantissa.split('.');
  const digits = whole + fraction;
  const first = digits.search(/[1-9]/);
  if (first < 0) return '0';
  let end = digits.length;
  while (digits[end - 1] === '0') end--;
  return digits.slice(first, end) + 'e' + (whole.length - first + Number(exponent));
}

/** A typed grid value must survive the request writer, including at the subnormal limit. */
export function readAxisJSON(text: string): unknown {
  return exact(text, 'axis');
}

function exact(text: string, kind: 'record' | 'file' | 'library' | 'axis'): unknown {
  return walk(
    text,
    (literal, value, path) => {
      if (WHOLE.test(literal)) return BigInt(literal);
      if (!Number.isFinite(value)) {
        if (kind === 'record') return value;
        throw new Error(
          `${place(path)} is ${literal}, a number too large for this browser to hold, so nothing was read.`,
        );
      }
      if (kind === 'library') return new LibraryFloat(literal);
      if (kind === 'axis') {
        if (decimal(literal) !== decimal(String(value)))
          throw new Error(
            `${place(path)} is ${literal}, which the browser would round to ${value}.`,
          );
        if (!lostDigits(value)) return value;
      }
      return Math.abs(value) < EXPONENT ? BigInt(value) : value;
    },
    kind === 'library' || kind === 'axis',
  );
}

/** A whole-number literal: digits with no fraction and no exponent. */
const WHOLE = /^-?\d+$/;

/** Validate first, then walk tokens with an explicit stack. Even deeply nested
 * documents take the same number path without a fallback to rounded values.
 */
function walk(
  text: string,
  large: (literal: string, value: number, path: string[]) => unknown,
  allDecimals = false,
): unknown {
  JSON.parse(text);
  const token = /\s*("[^"\\]*(?:\\.[^"\\]*)*"|[{}[\],:]|[^\s{}[\],:"]+)/y;
  const next = () => (token.exec(text) as RegExpExecArray)[1];
  const path: string[] = [];
  const root: unknown[] = [];
  const stack: (Record<string, unknown> | unknown[])[] = [root];
  do {
    const parent = stack[stack.length - 1];
    let head = next();
    if (head === ',') head = next();
    if (head === '}' || head === ']') {
      stack.pop();
      path.pop();
      continue;
    }
    let key = '';
    if (parent !== root) {
      if (Array.isArray(parent)) key = String(parent.length);
      else {
        key = JSON.parse(head);
        next(); // colon
        head = next();
      }
      path.push(key);
    }
    const container = head === '[' || head === '{';
    let value = head === '[' ? [] : head === '{' ? {} : JSON.parse(head);
    if (typeof value === 'number') {
      const integer = WHOLE.test(head);
      // Bound the conversion at Python's default integer digit limit.
      if (integer && head.length > (head[0] === '-' ? 4301 : 4300))
        throw new Error(`${place(path)} exceeds 4,300 digits. Studio cannot load this integer.`);
      if (roundedNumber(value) || !Number.isFinite(value) || (allDecimals && !integer))
        value = large(head, value, path);
    }
    if (Array.isArray(parent)) parent.push(value);
    else {
      // "__proto__" stays an ordinary data key and the last occurrence wins.
      Object.defineProperty(parent, key, {
        value,
        enumerable: true,
        writable: true,
        configurable: true,
      });
    }
    if (container) stack.push(value);
    else path.pop();
  } while (stack.length > 1);
  return root[0];
}

/** The whole number a browser writes for `value`, a whole double beyond 2**53 - 1. */
function writtenWhole(value: number): bigint {
  const [mantissa, exponent = '0'] = String(value).split('e');
  const [whole, fraction = ''] = mantissa.split('.');
  return BigInt(whole + fraction) * 10n ** BigInt(Number(exponent) - fraction.length);
}

/** At most this many numbers are named in one refusal. */
const NAMED = 5;

/**
 * Read a file that a draft is loaded from: a workflow, a draft, or the workflow text edited in
 * Create. A draft holds plain numbers, so a whole number that a double cannot hold would be
 * inspected, sent and exported as another number. A refusal names up to five examples and
 * leaves the draft as it was. A file a browser wrote
 * never holds one: a browser writes the shortest text of each double, which reads back as the
 * same double, and a number written with a fraction or an exponent is a float by its own text.
 */
export function readDraftJSON(text: string, label: string): unknown {
  const changed: string[] = [],
    unheld: string[] = [];
  let changedCount = 0,
    unheldCount = 0;
  const value = walk(text, (literal, double, path) => {
    if (!Number.isFinite(double)) {
      if (++unheldCount <= NAMED) unheld.push(`${place(path)} is ${literal}`);
    } else if (WHOLE.test(literal) && writtenWhole(double) !== BigInt(literal)) {
      if (++changedCount <= NAMED) changed.push(`${place(path)} is ${literal}`);
    }
    return double;
  });
  // A number too large for a double would load as Infinity and be sent as null.
  if (unheld.length)
    throw new Error(
      `${label} was not loaded: ${unheld.join(', ')}${unheldCount > NAMED ? ` and ${unheldCount - NAMED} more` : ''}. ${unheldCount === 1 ? 'That number is' : 'Those numbers are'} too large for this browser to hold. The draft is unchanged.`,
    );
  if (!changed.length) return value;
  const more = changedCount - NAMED;
  const named = changed.join(', ') + (more > 0 ? ` and ${more} more` : '');
  throw new Error(
    `${label} was not loaded: ${named}. This browser holds whole numbers exactly only up to ${Number.MAX_SAFE_INTEGER}, so it would send and export ${changedCount === 1 ? 'that number' : 'those numbers'} changed. The draft is unchanged.`,
  );
}

/** Record reads always use the exact path, including deeply nested records. */
export const readExactJSON = parseExactJSON;

/** The refusal for a rounded number at `path`, so no copy or export ever holds one. */
function roundedError(path: string): Error {
  return new Error(
    `${path} is a whole number above ${Number.MAX_SAFE_INTEGER} that this browser holds rounded, so Studio wrote nothing.`,
  );
}

/**
 * The text JSON.stringify(value, null, 2) writes, with each BigInt written as its digits. A
 * rounded number stops the write, so the text never holds a value the record does not. Nesting
 * deeper than this walk's call stack writes with JSON.stringify itself, which reaches further;
 * it still refuses a rounded number, and it cannot write a BigInt that deep.
 */
export function writeExactJSON(value: unknown): string {
  try {
    return writeNested(value);
  } catch (error) {
    if (!(error instanceof RangeError)) throw error;
  }
  // A loop, not a replacer, so the check reaches as deep as JSON.stringify does.
  const stack: [unknown, string][] = [[value, '']];
  for (let entry = stack.pop(); entry; entry = stack.pop()) {
    const [item, key] = entry;
    if (lostDigits(item)) throw roundedError(key);
    if (typeof item === 'bigint')
      throw new Error(
        `${key} holds ${item} too deep in the record to write exactly, so Studio wrote nothing.`,
      );
    if (item !== null && typeof item === 'object')
      for (const [name, child] of Object.entries(item)) stack.push([child, name]);
  }
  return JSON.stringify(value, null, 2);
}

/**
 * The text of a request body: what JSON.stringify writes, and for a body that holds a BigInt the
 * same text with each BigInt as its digits, so a record read exactly is sent exactly. A plain
 * number is written as JSON.stringify writes it; this is a writer, not a check.
 */
export function writeBody(value: unknown): string {
  try {
    return JSON.stringify(value);
  } catch (error) {
    if (!(error instanceof TypeError)) throw error;
  }
  const write = (item: unknown): string | undefined => {
    if (item instanceof LibraryFloat) return item.literal;
    if (typeof item === 'bigint') return item.toString();
    if (item === null || typeof item !== 'object') return JSON.stringify(item);
    if ('toJSON' in item && typeof item.toJSON === 'function') return write(item.toJSON());
    const list = Array.isArray(item);
    const parts: string[] = [];
    for (const [key, child] of Object.entries(item)) {
      const text = write(child);
      // As JSON.stringify does: an object leaves out what has no JSON text, and a list writes null.
      if (text !== undefined) parts.push(list ? text : `${JSON.stringify(key)}:${text}`);
      else if (list) parts.push('null');
    }
    return list ? `[${parts.join(',')}]` : `{${parts.join(',')}}`;
  };
  return write(value) as string;
}

/**
 * Display a record with writeExactJSON. If that refuses a rounded input or a deeply nested
 * BigInt, try the browser's writer with each BigInt shown as its digits in quotes.
 */
export function showExactJSON(value: unknown): string {
  try {
    return writeExactJSON(value);
  } catch {
    return JSON.stringify(
      value,
      (_key, item: unknown) => (typeof item === 'bigint' ? item.toString() : item),
      2,
    );
  }
}

function writeNested(value: unknown): string {
  const path: string[] = [];
  const write = (item: unknown, indent: string): string => {
    if (typeof item === 'bigint') return item.toString();
    if (lostDigits(item)) throw roundedError(path.join('.'));
    if (item === null || typeof item !== 'object') return JSON.stringify(item);
    const inner = `${indent}  `,
      list = Array.isArray(item),
      parts: string[] = [];
    for (const [key, child] of Object.entries(item)) {
      // As JSON.stringify does: an object leaves these out, and a list writes null.
      if (child === undefined || typeof child === 'function' || typeof child === 'symbol') {
        if (list) parts.push('null');
        continue;
      }
      path.push(key);
      const text = write(child, inner);
      path.pop();
      parts.push(list ? text : `${JSON.stringify(key)}: ${text}`);
    }
    const [open, close] = list ? ['[', ']'] : ['{', '}'];
    return parts.length
      ? `${open}\n${inner}${parts.join(`,\n${inner}`)}\n${indent}${close}`
      : open + close;
  };
  return write(value, '');
}
