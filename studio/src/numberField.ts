/** What the text in a number box means right now. */
export type NumberText =
  { kind: 'number'; value: number } | { kind: 'empty' } | { kind: 'partial' };

const NUMBER = /^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/;

/** Read decimal digits before converting to a double, which can round a fraction to an integer. */
export function exactInteger(text: string): number | undefined {
  const parts = /^([+-]?)(\d*)(?:\.(\d*))?(?:[eE]([+-]?\d+))?$/.exec(text.trim());
  if (!parts) return undefined;
  const [, sign, whole, fraction = '', exponent = '0'] = parts;
  const digits = whole + fraction;
  if (!digits) return undefined;
  const first = digits.search(/[1-9]/);
  if (first < 0) return sign === '-' ? -0 : 0;
  // The point must fall within 16 places of the first nonzero digit. Even an exponent
  // that overflows a double can only fail this bound. Never pad to an unchecked length.
  const places = whole.length - first + Number(exponent);
  if (places < 1 || places > 16 || /[1-9]/.test(digits.slice(first + places))) return undefined;
  const value = Number(sign + digits.slice(first, first + places).padEnd(places, '0'));
  return Number.isSafeInteger(value) ? value : undefined;
}

/**
 * Read a number box. A browser reports "" for both a cleared box and a partial
 * entry such as "-" or "1e"; only `badInput` tells them apart, so a partial
 * entry is never read as empty and never as 0.
 */
export function readNumberText(text: string, badInput = false, exact = false): NumberText {
  if (badInput) return { kind: 'partial' };
  const trimmed = text.trim();
  if (trimmed === '') return { kind: 'empty' };
  if (exact) {
    const value = exactInteger(trimmed);
    return value === undefined ? { kind: 'partial' } : { kind: 'number', value };
  }
  if (!NUMBER.test(trimmed)) return { kind: 'partial' };
  const value = Number(trimmed);
  return Number.isFinite(value) ? { kind: 'number', value } : { kind: 'partial' };
}

/** Show the stored value, or nothing when no finite number is stored; never a default. */
export function displayNumber(value: unknown): string {
  if (typeof value === 'bigint') return value.toString();
  return typeof value === 'number' && Number.isFinite(value) ? String(value) : '';
}

/** What the draft holds, in the sentences below: a number, or text for a value no one number shows. */
const heldText = (stored: unknown) =>
  typeof stored === 'string' && stored ? stored : displayNumber(stored) || 'empty';

/**
 * Why Generate waits while a numeric input shows text that is not the draft's stored value.
 * `shown` is that text, blank when the browser reports none, and null when the box matches.
 */
export function numberBoxBlocker(
  label: string,
  shown: string | null,
  stored: unknown,
  integer: boolean,
  min?: number,
): string {
  if (shown === null) return '';
  const held = heldText(stored);
  const kind = integer
    ? min !== undefined
      ? `a whole number from ${min} to ${Number.MAX_SAFE_INTEGER}`
      : 'a whole number within the browser safe integer range'
    : min !== undefined
      ? `a finite number of ${min} or above`
      : 'a finite number';
  return `${label} shows ${shown.trim() || 'no finished number'}, while the draft holds ${held}. Enter ${kind}, or leave the box to keep the stored value.`;
}

/**
 * The note shown after a numeric box loses focus with text it did not commit, so returning to
 * the stored value is never silent. `left` is that rejected text, or null for none.
 */
export function numberBoxNote(label: string, left: string | null, stored: unknown): string {
  if (left === null) return '';
  const text = left.trim();
  const held = heldText(stored);
  const what = text ? `did not take ${text}` : 'held no finished number when it was left';
  return `${label} ${what}: keeping ${held}${typeof stored === 'string' ? '' : ', as the box now shows'}.`;
}

export interface NumberFieldOptions {
  /** The stored value the box shows whenever it does not have focus. */
  value: unknown;
  /** Receives each valid number, or null when a nullable box is cleared. */
  commit: (value: number | null) => void;
  /** Commit null for a cleared box; otherwise a cleared box shows the stored value again on blur. */
  nullable?: boolean;
  /** Commit only whole numbers. In exact mode the typed decimal itself must be whole. */
  integer?: boolean | 'exact';
  min?: number;
  max?: number;
  /** Commit on each keystroke (default) or only when the box reports a change. */
  event?: 'input' | 'change';
  /**
   * Told the box's text while that text is not the stored value ("" when the browser reports
   * none), and null once the box shows the stored value again. `left` says that it shows the
   * stored value because focus left it: a text it was told of just before was not taken.
   */
  unsettled?: (text: string | null, left: boolean) => void;
}

/** Decide what a box commits for its current text, or undefined when it commits nothing. */
export function committedValue(
  text: NumberText,
  options: Pick<NumberFieldOptions, 'value' | 'nullable' | 'integer' | 'min' | 'max'>,
): number | null | undefined {
  if (text.kind === 'empty') return options.nullable && options.value !== null ? null : undefined;
  if (text.kind !== 'number') return undefined;
  const { value } = text;
  if (options.integer && !Number.isSafeInteger(value)) return undefined;
  if (options.min !== undefined && value < options.min) return undefined;
  if (options.max !== undefined && value > options.max) return undefined;
  return Object.is(value, options.value) ? undefined : value;
}

interface NumberInputElement {
  value: string;
  disabled?: boolean;
  validity?: { badInput?: boolean };
  ownerDocument?: { activeElement?: unknown } | null;
  addEventListener(type: string, listener: () => void): void;
  removeEventListener(type: string, listener: () => void): void;
}

/**
 * Svelte action for a number box. While the box has focus it keeps the typed
 * text, so the stored value never rewrites a partial entry such as "-0." and
 * the sign or decimal point is never lost; it shows the stored value again
 * when focus leaves.
 */
export function numberField(node: NumberInputElement, options: NumberFieldOptions) {
  let current = options;
  let focused = node.ownerDocument?.activeElement === node;
  let settled = false;
  const show = () => {
    if (!focused || settled) {
      node.value = displayNumber(current.value);
      settled = false;
    }
  };
  const entry = () =>
    readNumberText(node.value, node.validity?.badInput, current.integer === 'exact');
  /** The box's text when it does not stand for the stored value, else null. */
  const pending = () => {
    if (node.disabled) return null;
    const text = entry();
    const stored =
      typeof current.value === 'bigint'
        ? !node.validity?.badInput && node.value.trim() === current.value.toString()
        : text.kind === 'number'
          ? text.value === current.value
          : text.kind === 'empty' &&
            (current.value === null || current.value === undefined) &&
            (!!current.nullable || !focused);
    return stored ? null : node.value;
  };
  const read = () => {
    const next = committedValue(entry(), current);
    if (next !== undefined) {
      if (event === 'change') settled = true;
      current.commit(next);
      if (settled) {
        queueMicrotask(() => {
          if (settled) show();
        });
      }
    }
    // A value just committed is the stored value, whether or not the options show it yet.
    current.unsettled?.(next !== undefined ? null : pending(), false);
  };
  const track = () => {
    settled = false;
    current.unsettled?.(pending(), false);
  };
  const focus = () => {
    focused = true;
  };
  const blur = () => {
    focused = false;
    settled = false;
    show();
    current.unsettled?.(null, true);
  };
  const event = options.event ?? 'input';
  node.addEventListener(event, read);
  if (event === 'change') node.addEventListener('input', track);
  node.addEventListener('focus', focus);
  node.addEventListener('blur', blur);
  show();
  return {
    update(next: NumberFieldOptions) {
      current = next;
      show();
      current.unsettled?.(pending(), false);
    },
    destroy() {
      settled = false;
      current.unsettled?.(null, false);
      node.removeEventListener(event, read);
      if (event === 'change') node.removeEventListener('input', track);
      node.removeEventListener('focus', focus);
      node.removeEventListener('blur', blur);
    },
  };
}
