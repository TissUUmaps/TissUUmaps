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
   * Other error responses are returned as they are. For files that have to
   * exist, use {@link HTTPUtils.fetchOrThrow}, as denied access is reported as a
   * missing file here.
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

  /**
   * Works like `fetch`, but throws for every error response
   *
   * For files that may be missing, see {@link HTTPUtils.fetchIfExists}.
   *
   * @param input - See `fetch`
   * @param init - See `fetch`; its `signal` aborts the request
   * @returns A promise that resolves to the successful response
   * @throws Error if the server answers with an error; see also `fetch`
   */
  static async fetchOrThrow(
    input: RequestInfo | URL,
    init?: RequestInit,
  ): Promise<Response> {
    const { signal } = init ?? {};
    signal?.throwIfAborted();
    const response = await fetch(input, init);
    if (!response.ok) {
      await response.body?.cancel();
      const url = input instanceof Request ? input.url : String(input);
      throw new Error(
        `Failed to fetch '${url}': ${response.status} ${response.statusText}`,
      );
    }
    return response;
  }
}
