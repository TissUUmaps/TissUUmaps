/**
 * Turns a name into a file name without extension
 *
 * Whitespace is replaced by hyphens and any other non-alphanumeric characters
 * are removed, falling back to `Untitled`.
 *
 * @param name - The name, e.g. of a project
 * @returns The file name
 */
export function sanitizeFileName(name: string): string {
  const fileName = name
    .trim()
    .replace(/\s+/g, "-")
    .replace(/[^a-zA-Z0-9_-]+/g, "")
    .replace(/^[-_]+|[-_]+$/g, "");
  return fileName || "Untitled";
}
