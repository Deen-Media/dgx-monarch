import { ApiError, DEFAULT_REQUEST_BYTES, requireRecordIdentity } from './api.ts';
import { readLibraryJSON, writeBody } from './exactJson.ts';

/** A partial import response cannot establish completion of the retained request. */
export function requireLibraryReceipt(value: unknown): void {
  requireRecordIdentity(value);
  const result = value as { imported?: unknown; repair_list?: unknown };
  if (
    !Number.isSafeInteger(result.imported) ||
    Number(result.imported) < 0 ||
    !Array.isArray(result.repair_list)
  )
    throw new Error('Library import receipt is incomplete. Reconcile the retained request.');
}

/** Whether the companion refused a conflict choice because its record changed or is gone. */
export const staleChoice = (cause: unknown) =>
  cause instanceof ApiError && cause.code === 'revision_conflict';
/** What the page says when a review comes back without the choices made before it. */
export const CHOOSE_AGAIN =
  'A record in conflict changed after you chose, so your choices were dropped. Choose again below.';

/**
 * The companion's library limit. It counts the text without indentation and with every character
 * outside printable ASCII written as an escape, six bytes for each UTF-16 unit.
 */
export const LIBRARY_BYTES = 4 * 1024 * 1024;
/**
 * The largest library file the page reads. Indentation can multiply a file's size, and the
 * limit is on the text without it, so a file is read up to this size and judged by what the
 * import sends.
 */
export const LIBRARY_FILE_BYTES = 16 * LIBRARY_BYTES;

const mib = (bytes: number) => `${Number((bytes / 1048576).toFixed(1))} MiB`;

/** Refuse a file too large to read at all, before reading it. */
export function checkLibraryFile(size: number): void {
  if (size > LIBRARY_FILE_BYTES)
    throw new Error(
      `This file is ${size} bytes; library files above ${mib(LIBRARY_FILE_BYTES)} (${LIBRARY_FILE_BYTES} bytes) are not read. A library is limited to ${mib(LIBRARY_BYTES)} without indentation.`,
    );
}

/** Export compactly and leave room for the initial review. Choices are checked at each review. */
export function libraryText(library: unknown): string {
  checkLibraryRequest({ library, mode: 'merge', choices: {} });
  return writeBody(library);
}

export function checkLibraryRequest(body: unknown): void {
  const bytes = new TextEncoder().encode(writeBody(body)).length;
  if (bytes > DEFAULT_REQUEST_BYTES)
    throw new Error(
      `The library request needs ${bytes} bytes including review details. The limit is ${mib(DEFAULT_REQUEST_BYTES)} (${DEFAULT_REQUEST_BYTES} bytes). Export smaller projects separately.`,
    );
}

/**
 * Read a chosen library file. Whole numbers above 2**53 - 1, such as a saved seed, read as
 * BigInt and are sent with every digit. A float too large for a double is refused by name.
 * Check the compact library here. The full request, including conflict choices, must also
 * fit before sending it for review.
 */
export function parseLibrary(text: string): unknown {
  const library = readLibraryJSON(text);
  const compact = writeBody(library);
  let size = compact.length;
  for (let i = 0; i < compact.length; i++) if (compact.charCodeAt(i) > 126) size += 5;
  if (size > LIBRARY_BYTES)
    throw new Error(
      `The companion counts this library as ${size} bytes, without indentation and with each character outside ASCII as at least six. The limit is ${mib(LIBRARY_BYTES)} (${LIBRARY_BYTES} bytes). Export one project at a time to split it.`,
    );
  return library;
}
