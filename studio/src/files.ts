import { writeExactJSON } from './exactJson.ts';

// A click only starts a download: the browser reads the URL later, and later still where it
// asks for a folder first, a phone hands the file to an app, or the file is a large video.
const DOWNLOAD_URL_MS = 60_000;

/** Download a blob under a name, and let its memory go a minute later. */
export function saveBlob(blob: Blob, name: string) {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = name;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), DOWNLOAD_URL_MS);
}

/** Download JSON without submitting source paths or data to another origin. */
export function exportJSON(value: unknown, name: string) {
  exportText(writeExactJSON(value), name);
}

/** The name of a JSON download. An imported file's name brings the extension with it. */
export const jsonName = (name: string) => (/\.json$/i.test(name) ? name : `${name}.json`);

/** Download text exactly as given, such as a stored record that no longer parses. */
export function exportText(text: string, name: string) {
  saveBlob(new Blob([text], { type: 'application/json' }), name);
}
