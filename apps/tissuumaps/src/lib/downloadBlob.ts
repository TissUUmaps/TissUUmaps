/**
 * Downloads a blob as a file
 *
 * @param blob - The file content
 * @param fileName - The name of the downloaded file, with extension
 */
export function downloadBlob(blob: Blob, fileName: string): void {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.download = fileName;
  link.href = url;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
}
