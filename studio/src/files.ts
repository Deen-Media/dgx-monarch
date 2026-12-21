import { writeExactJSON } from './exactJson.ts';

/** Download JSON without submitting source paths or data to another origin. */
export function exportJSON(value: unknown, name: string) {
  exportText(writeExactJSON(value), name);
}

/** Download text exactly as given, such as a stored record that no longer parses. */
export function exportText(text: string, name: string) {
  const url = URL.createObjectURL(new Blob([text], { type: 'application/json' }));
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = name;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
