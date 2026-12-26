import { writeBody } from './exactJson.ts';

export const API_VERSION = '1';
/** The companion's request ceiling when its capabilities do not publish one. */
export const DEFAULT_REQUEST_BYTES = 4 * 1024 * 1024;
/** How long the page waits for an ordinary answer. The companion's own work is not stopped by it. */
export const REQUEST_LIMIT_MS = 20_000;
/**
 * The most of a refusal's body the page reads. The companion's own refusals are a sentence or
 * two; one that repeats names from a workflow is longer, and past this no reader could use it.
 */
export const REFUSAL_BYTES = 64 * 1024;
export class ApiError extends Error {
  status: number;
  code?: string;
  constructor(status: number, message: string, code?: string) {
    super(message);
    this.status = status;
    this.code = code;
  }
}
/** An acknowledgement without its durable identity cannot settle a mutation. */
export function requireRecordIdentity<T>(value: T): T {
  if (
    !value ||
    typeof value !== 'object' ||
    !('id' in value) ||
    typeof value.id !== 'string' ||
    !value.id
  )
    throw new Error(
      'The companion response has no durable record identity. Reconcile the retained request.',
    );
  return value;
}
export class StudioClient {
  token: string;
  constructor(token: string) {
    this.token = token;
  }
  /**
   * `parse` reads the response text; readExactJSON keeps whole numbers above 2**53 - 1 exact.
   * `limit` is how long to wait in milliseconds. 0 waits until the companion answers: for a
   * review whose work can take minutes, since only a plan the page received can be applied.
   */
  async request<T = any>(
    path: string,
    body?: unknown,
    method?: string,
    parse: (text: string) => unknown = JSON.parse,
    limit = REQUEST_LIMIT_MS,
  ): Promise<T> {
    const controller = new AbortController();
    const timeout = limit > 0 ? setTimeout(() => controller.abort(), limit) : undefined;
    try {
      const response = await fetch(`/api/v1${path}`, {
        method: method ?? (body === undefined ? 'GET' : 'POST'),
        headers: {
          Authorization: `Bearer ${this.token}`,
          'X-DGXM-Schema': `${API_VERSION}.0`,
          ...(body === undefined ? {} : { 'Content-Type': 'application/json' }),
        },
        // A record read exactly holds BigInts, which writeBody sends with every digit.
        body: body === undefined ? undefined : writeBody(body),
        signal: controller.signal,
        credentials: 'same-origin',
        cache: 'no-store',
      });
      if (!response.ok) throw refusal(response.status, await refusalBody(response));
      return parse(await response.text()) as T;
    } catch (cause) {
      if (!controller.signal.aborted || cause instanceof ApiError) throw cause;
      // The browser's own words name an aborted operation, which nobody aborted.
      throw new Error(
        `The companion did not answer within ${limit / 1000} seconds. It may still finish this request.`,
        { cause },
      );
    } finally {
      clearTimeout(timeout);
    }
  }
  async thumbnail(id: string, signal?: AbortSignal): Promise<Blob> {
    return this.media(id, signal, true);
  }
  async media(id: string, signal?: AbortSignal, thumbnail = false): Promise<Blob> {
    const response = await fetch(
      `/api/v1/artifacts/${encodeURIComponent(id)}/${thumbnail ? 'thumbnail' : 'file'}`,
      {
        headers: { Authorization: `Bearer ${this.token}` },
        cache: 'no-store',
        signal,
      },
    );
    if (!response.ok) throw refusal(response.status, await refusalBody(response));
    const limit = thumbnail ? 512 * 1024 : 64 * 1024 * 1024;
    const size = Number(response.headers.get('Content-Length') ?? 0);
    if (size > limit) {
      await response.body?.cancel();
      throw new Error(
        thumbnail
          ? 'Thumbnail exceeds the 512 KiB display budget.'
          : 'Media exceeds the 64 MiB display budget.',
      );
    }
    if (!response.body) throw new Error('Media response has no body.');
    const reader = response.body.getReader();
    const chunks: Uint8Array<ArrayBuffer>[] = [];
    let received = 0;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      received += value.byteLength;
      if (received > limit) {
        await reader.cancel();
        throw new Error(
          thumbnail
            ? 'Thumbnail exceeds the 512 KiB display budget.'
            : 'Media exceeds the 64 MiB display budget.',
        );
      }
      chunks.push(value as Uint8Array<ArrayBuffer>);
    }
    return new Blob(chunks, { type: mediaType(response.headers.get('Content-Type')) });
  }
}

/** The types the page shows: named raster images, and the video and audio families. */
const MEDIA =
  /^(image\/(png|jpeg|webp|gif|avif|bmp|tiff|apng)|(video|audio)\/[a-z0-9][a-z0-9.+-]*)$/;

/**
 * The type a media Blob is given. The companion names it from the file's name; anything outside
 * the closed list above, such as HTML or SVG, which a browser would open as a document that can
 * run script, becomes plain bytes: a raster picture or a video is still shown by an image or
 * video element, and the file is still downloadable.
 */
export function mediaType(header: string | null | undefined): string {
  const type = (header ?? '').split(';')[0].trim().toLowerCase();
  return MEDIA.test(type) ? type : 'application/octet-stream';
}

/** Say what an HTTP status means when the refusal carries no readable message. */
export function statusMessage(status: number): string {
  if (status === 401) return 'The companion refused the owner token (HTTP 401).';
  if (status === 403) return 'The companion refused this request (HTTP 403).';
  if (status === 404) return 'The companion has no such record or route (HTTP 404).';
  if (status === 413) return 'The request is larger than the companion accepts (HTTP 413).';
  if (status === 502 || status === 503 || status === 504)
    return `The companion or a proxy in front of it did not answer (HTTP ${status}).`;
  if (status >= 500) return `The companion failed while handling the request (HTTP ${status}).`;
  return `The companion refused the request (HTTP ${status}).`;
}

/** A refusal's JSON envelope, or null when its body is missing, over REFUSAL_BYTES or not JSON. */
async function refusalBody(response: Response): Promise<unknown> {
  if (!response.body) return null;
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let text = '';
  let received = 0;
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    received += value.byteLength;
    if (received > REFUSAL_BYTES) {
      // The status is known, so a cancel that fails or never ends must not hide it.
      reader.cancel().catch(() => {});
      return null;
    }
    text += decoder.decode(value, { stream: true });
  }
  try {
    return JSON.parse(text + decoder.decode());
  } catch {
    return null;
  }
}

/** Build the error for a refused request, from the JSON envelope when one is readable. */
export function refusal(status: number, data: unknown): ApiError {
  const body = data && typeof data === 'object' ? (data as Record<string, any>) : {};
  const error = body.error;
  const text = (value: unknown) => (typeof value === 'string' && value.trim() ? value : undefined);
  const message =
    text(error) ?? text(error?.message) ?? text(body.message) ?? statusMessage(status);
  return new ApiError(status, message, typeof error?.code === 'string' ? error.code : undefined);
}

/** The request ceiling the companion publishes in `capabilities.limits.request_bytes`. */
export function requestLimit(capabilities: { limits?: { request_bytes?: unknown } }): number {
  const value = capabilities.limits?.request_bytes;
  return typeof value === 'number' && Number.isSafeInteger(value) && value > 0
    ? value
    : DEFAULT_REQUEST_BYTES;
}

const mib = (bytes: number) => `${Number((bytes / 1048576).toFixed(1))} MiB`;

/**
 * Refuse a file before reading it. Indentation is dropped when a workflow is
 * sent, so a file may be up to twice the request limit; the encoded request is
 * then checked against the exact limit.
 */
export function checkImportFile(size: number, limit: number, label: string) {
  if (size > 2 * limit)
    throw new Error(
      `${label} is ${mib(size)}; files above ${mib(2 * limit)} are not read, because the companion accepts requests up to ${mib(limit)}.`,
    );
}

/** Refuse a request body the companion would refuse with HTTP 413. */
export function checkRequestBody(body: unknown, limit: number, label: string) {
  const size = new TextEncoder().encode(writeBody(body)).length;
  if (size > limit)
    throw new Error(
      `${label} needs a ${mib(size)} request; the companion accepts requests up to ${mib(limit)}.`,
    );
}
