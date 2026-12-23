import type { StudioClient } from './api';
import type { RecordKind, Snapshot, StoredRecord } from './contracts';
import { readExactJSON } from './exactJson.ts';
import { RECORD_BYTE_LIMIT, RECORD_ROW_LIMIT, recordBytes } from './recordRetention.ts';

/**
 * A text that changes with a kind's saved records. The snapshot lists the newest 200, so the
 * removal of an older one shows only in how many it leaves out.
 */
export function catalogRevision(
  { records, omitted }: Pick<Snapshot, 'records' | 'omitted'>,
  kind: RecordKind,
): string {
  const listed = (records[kind] ?? []).map((row) => `${row.id}:${row.revision}`);
  return [...listed, omitted?.[kind] ?? 0].join(',');
}

/** The durable library permits 2,000 records per kind; fetch every bounded page. */
export async function loadRecordCatalog(
  client: StudioClient,
  kind: RecordKind,
): Promise<StoredRecord[]> {
  const records = new Map<string, StoredRecord>();
  let offset: number | null = 0;
  let read = 0,
    bytes = 2;
  while (offset !== null && read < RECORD_ROW_LIMIT) {
    const result: { records: StoredRecord[]; next_offset: number | null } = await client.request(
      `/records/${kind}?limit=200&offset=${offset}`,
      undefined,
      'GET',
      readExactJSON,
    );
    read += result.records.length;
    if (read > RECORD_ROW_LIMIT)
      throw new Error(
        'The catalog exceeds the 2,000-record browser limit. Browse it by window in the Project library.',
      );
    for (const record of result.records) {
      const previous = records.get(record.id);
      bytes += recordBytes(record) - (previous ? recordBytes(previous) : 0);
      if (bytes > RECORD_BYTE_LIMIT)
        throw new Error(
          'This catalog exceeds the 8 MiB browser limit. Browse records by window in the Project library. No partial catalog was loaded.',
        );
      if (records.size < RECORD_ROW_LIMIT || previous) records.set(record.id, record);
    }
    if (
      result.next_offset !== null &&
      (!Number.isInteger(result.next_offset) ||
        result.next_offset <= offset ||
        !result.records.length)
    )
      throw new Error('The companion returned a non-advancing library page.');
    offset = result.next_offset;
  }
  if (offset !== null)
    throw new Error(
      'This catalog exceeds the 2,000-record browser limit. Browse it by window in the Project library.',
    );
  return [...records.values()];
}

/**
 * Read one record back by identity. The companion has no single-record route, so page through
 * the kind, newest first, and keep only the match; no catalog is held in memory.
 */
export async function findRecord(
  client: StudioClient,
  kind: RecordKind,
  id: string,
): Promise<StoredRecord | null> {
  let offset: number | null = 0;
  for (let pages = 0; offset !== null && pages <= RECORD_ROW_LIMIT; pages++) {
    const result: { records: StoredRecord[]; next_offset: number | null } = await client.request(
      `/records/${kind}?limit=200&offset=${offset}`,
      undefined,
      'GET',
      readExactJSON,
    );
    const match = result.records.find((record) => record.id === id);
    if (match) return match;
    if (
      result.next_offset !== null &&
      (!Number.isInteger(result.next_offset) ||
        result.next_offset <= offset ||
        !result.records.length)
    )
      throw new Error('The companion returned a non-advancing library page.');
    offset = result.next_offset;
  }
  return null;
}
