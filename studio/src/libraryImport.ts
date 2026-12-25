import { DEFAULT_REQUEST_BYTES, requireRecordIdentity } from './api.ts';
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

/** The companion's library limit: the size of a library's text without indentation. */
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
      `This file is ${mib(size)}; library files above ${mib(LIBRARY_FILE_BYTES)} are not read. A library is limited to ${mib(LIBRARY_BYTES)} without indentation.`,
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
  const size = new TextEncoder().encode(writeBody(library)).length;
  if (size > LIBRARY_BYTES)
    throw new Error(
      `This library is ${mib(size)} without indentation; library imports are limited to ${mib(LIBRARY_BYTES)}. Export one project at a time to split it.`,
    );
  return library;
}
