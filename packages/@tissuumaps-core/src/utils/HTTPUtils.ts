/** Utility methods for HTTP requests */
export class HTTPUtils {
  /**
   * The HTTP statuses that mean a file is missing: Not Found (404), Gone (410),
   * and Forbidden (403), which object stores answer for missing keys when
   * listing is not allowed, and web servers for directories without an index
   */
  static readonly missingStatuses: ReadonlySet<number> = new Set([
    403, 404, 410,
  ]);

  /**
   * Works like `fetch`, but resolves to `null` if the file is missing (see
   * {@link HTTPUtils.missingStatuses})
   *
   * Other error responses are returned as they are. Not for files that have to
   * exist, as denied access is reported as a missing file.
   *
   * @param input - See `fetch`
   * @param init - See `fetch`; its `signal` aborts the request
   * @returns A promise that resolves to the response, or to `null` if the file
   * is missing
   * @throws See `fetch`
   */
  static async fetchIfExists(
    input: RequestInfo | URL,
    init?: RequestInit,
  ): Promise<Response | null> {
    const { signal } = init ?? {};
    signal?.throwIfAborted();
    const response = await fetch(input, init);
    if (HTTPUtils.missingStatuses.has(response.status)) {
      await response.body?.cancel();
      return null;
    }
    return response;
  }
}
