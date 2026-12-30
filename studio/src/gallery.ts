import type { Artifact, Job } from './contracts';
import { writeExactJSON } from './exactJson.ts';

export interface GalleryFilter {
  query: string;
  kind: string;
  operation: string;
  model: string;
  status: string;
  project: string;
  from: string;
  until: string;
  sort: string;
}
export interface GalleryEntry {
  artifact: Artifact;
  job?: Job;
  operation: string;
  models: string[];
  status: string;
  project: string;
}
/** Nesting deeper than this is compared, and shown, as one value. */
export const COMPARE_DEPTH = 12;
/** A value with fields or items of its own. */
const filled = (value: unknown) =>
  value !== null && typeof value === 'object' && Object.keys(value).length > 0;
/**
 * Every value in `value` under its own path. A map's key joins with a dot and a list's index reads
 * `[0]`. A dot, opening square bracket or backslash inside a key is escaped so two shapes never
 * share a path: a key that holds a dot is not a nested key, and a list is not a map keyed by its
 * indices. An empty list or map below the top is a value of its own, so it differs from a missing
 * key and from the other kind.
 */
export function scalarLeaves(value: unknown, prefix = '', depth = 0): Record<string, unknown> {
  // Past the bound the rest of the field is one leaf, so a difference inside it still shows.
  if (
    depth > COMPARE_DEPTH ||
    value === null ||
    typeof value !== 'object' ||
    (depth && !filled(value))
  )
    return { [prefix]: value };
  const list = Array.isArray(value);
  return Object.fromEntries(
    Object.entries(value).flatMap(([key, item]) => {
      // A literal backslash is already escaped, so this cannot name an ordinary key.
      const name = key === '' ? '\\0' : key.replace(/[\\.[]/g, '\\$&');
      const path = list ? `${prefix}[${key}]` : prefix ? `${prefix}.${name}` : name;
      return Object.entries(scalarLeaves(item, path, depth + 1));
    }),
  );
}
export function galleryEntries(artifacts: Artifact[], jobs: Job[]): GalleryEntry[] {
  const byId = new Map(jobs.map((job) => [job.id, job]));
  return artifacts.map((artifact) => {
    const job = byId.get(artifact.job_id ?? '');
    const leaves = scalarLeaves(job?.submission ?? artifact.metadata ?? {});
    const models = [
      ...new Set(
        Object.entries(leaves)
          .filter(
            ([key, value]) => /model|ckpt|unet|checkpoint/i.test(key) && typeof value === 'string',
          )
          .map(([, value]) => String(value)),
      ),
    ];
    return {
      artifact,
      job,
      models,
      operation: String(
        job?.submission.requested?.operation ??
          artifact.operation ??
          artifact.metadata?.operation ??
          'unknown',
      ),
      status: job?.state ?? artifact.status ?? artifact.state ?? 'unknown',
      project: String(artifact.project_id ?? job?.submission.project_id ?? ''),
    };
  });
}
/** Media kinds the companion records; uploads carry their own kinds. */
export const GALLERY_KINDS = [
  { value: '', label: 'All media' },
  { value: 'image', label: 'Images' },
  { value: 'video', label: 'Video' },
  { value: 'input', label: 'Uploaded inputs' },
  { value: 'mask', label: 'Uploaded masks' },
];
/** Output states. Intermediate previews are a flag on the artifact, not a state. */
export const GALLERY_STATES = [
  { value: '', label: 'All states' },
  { value: 'succeeded', label: 'succeeded' },
  { value: 'failed', label: 'failed' },
  { value: 'cancelled', label: 'cancelled' },
  { value: 'intermediate', label: 'Intermediate previews' },
];

/** Build the companion query for the gallery filters; every filter maps to a stored field. */
export function galleryQuery(
  filter: GalleryFilter,
  scope: { projectId: string; width?: string | number | null; height?: string | number | null },
): string {
  const params = new URLSearchParams({
    limit: '100',
    sort: filter.sort === 'oldest' ? 'oldest' : 'newest',
  });
  const day = (value: string, time: string) =>
    value ? String(new Date(`${value}T${time}`).getTime() / 1000) : '';
  const options: Record<string, string> = {
    q: filter.query,
    kind: filter.kind,
    operation: filter.operation,
    model: filter.model,
    status: filter.status === 'intermediate' ? '' : filter.status,
    intermediate: filter.status === 'intermediate' ? 'true' : '',
    project_id: scope.projectId,
    width: scope.width ? String(scope.width) : '',
    height: scope.height ? String(scope.height) : '',
    after: day(filter.from, '00:00:00'),
    before: day(filter.until, '23:59:59.999'),
  };
  for (const [key, value] of Object.entries(options)) if (value) params.set(key, value);
  return params.toString();
}

/**
 * ComfyUI does not report the size of generated outputs, so only uploads carry dimensions.
 * The size filters are useful only when a loaded row has them.
 */
export function hasDimensions(artifacts: Artifact[]): boolean {
  return artifacts.some((artifact) =>
    [artifact.metadata?.width, artifact.metadata?.height].some(
      (value) => typeof value === 'number' && Number.isFinite(value),
    ),
  );
}
export function virtualRows(
  count: number,
  width: number,
  height: number,
  top: number,
  rowHeight = 330,
) {
  const columns = Math.max(1, Math.floor(width / 250));
  const rows = Math.ceil(count / columns);
  const startRow = Math.max(0, Math.min(rows, Math.floor(top / rowHeight) - 1));
  const endRow = Math.min(rows, Math.ceil((top + height) / rowHeight) + 1);
  return {
    columns,
    start: startRow * columns,
    end: Math.min(count, endRow * columns),
    before: startRow * rowHeight,
    after: Math.max(0, (rows - endRow) * rowHeight),
  };
}
/**
 * A compared value as exact text: each BigInt as its digits, so seeds above 2**53 - 1 that
 * differ by one still differ. Null for a number this browser already holds rounded, which can
 * therefore never be said to match.
 */
function exactText(value: unknown): string | null {
  try {
    return writeExactJSON(value);
  } catch {
    return null;
  }
}
export interface ParameterDifference {
  key: string;
  left: unknown;
  right: unknown;
  /** The field nests deeper than COMPARE_DEPTH, so its rest is compared as one value. */
  whole?: boolean;
}
/** The closed summary line of a comparison. It gives a count only when both records were compared. */
export function comparisonTitle(
  differences: ParameterDifference[] | null,
  error: string,
  recorded: boolean,
): string {
  const state = !recorded
    ? 'nothing to compare: an uploaded input has no recorded settings'
    : error
      ? 'not compared: the records could not be read'
      : differences
        ? differences.length
        : 'loading';
  return `Parameter differences (${state})`;
}
export function parameterDifferences(left: unknown, right: unknown): ParameterDifference[] {
  const a = scalarLeaves(left),
    b = scalarLeaves(right);
  // Only a value with content of its own was cut off at the bound; an empty one is complete.
  const deep = filled;
  return [...new Set([...Object.keys(a), ...Object.keys(b)])]
    .sort()
    .filter((key) => {
      const text = exactText(a[key]);
      return text === null || text !== exactText(b[key]);
    })
    .map((key) => ({
      key,
      left: a[key],
      right: b[key],
      ...(deep(a[key]) || deep(b[key]) ? { whole: true } : {}),
    }));
}
/** A compared value as the differences table shows it, with every digit. */
export function differenceText(value: unknown): string {
  if (value === undefined) return 'Not recorded';
  return (
    exactText(value) ??
    `A whole number above ${Number.MAX_SAFE_INTEGER} that this browser holds rounded`
  );
}
