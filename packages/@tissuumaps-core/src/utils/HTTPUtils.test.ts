import { afterEach, describe, expect, it, vi } from "vitest";

import { HTTPUtils } from "./HTTPUtils";

const url = "https://data.example/file";

/** Stubs `fetch` to answer every request with the given response */
function stubFetch(response: Response) {
  const fetchMock = vi.fn(() => Promise.resolve(response));
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

describe("HTTPUtils", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  describe("fetchIfExists", () => {
    it.each([403, 404, 410])(
      "resolves to null for a %d response",
      async (status) => {
        const cancel = vi.fn();
        stubFetch(new Response(new ReadableStream({ cancel }), { status }));
        await expect(HTTPUtils.fetchIfExists(url)).resolves.toBeNull();
        expect(cancel).toHaveBeenCalledOnce();
      },
    );

    it.each([200, 206, 401, 416, 429, 500, 503])(
      "returns a %d response as it is",
      async (status) => {
        const response = new Response("body", { status });
        stubFetch(response);
        await expect(HTTPUtils.fetchIfExists(url)).resolves.toBe(response);
        expect(response.bodyUsed).toBe(false);
      },
    );

    it("passes the request on", async () => {
      const fetchMock = stubFetch(new Response());
      const init = {
        headers: { Range: "bytes=0-3" },
        signal: new AbortController().signal,
      };
      await HTTPUtils.fetchIfExists(url, init);
      expect(fetchMock).toHaveBeenCalledExactlyOnceWith(url, init);
    });

    it("rejects with the reason of an aborted signal", async () => {
      const fetchMock = stubFetch(new Response());
      const reason = new Error("aborted");
      await expect(
        HTTPUtils.fetchIfExists(url, { signal: AbortSignal.abort(reason) }),
      ).rejects.toBe(reason);
      expect(fetchMock).not.toHaveBeenCalled();
    });

    it("rejects when the request fails", async () => {
      const error = new TypeError("Failed to fetch");
      vi.stubGlobal(
        "fetch",
        vi.fn(() => Promise.reject(error)),
      );
      await expect(HTTPUtils.fetchIfExists(url)).rejects.toBe(error);
    });
  });

  describe("fetchOrThrow", () => {
    it.each([200, 206])("returns a %d response as it is", async (status) => {
      const response = new Response("body", { status });
      stubFetch(response);
      await expect(HTTPUtils.fetchOrThrow(url)).resolves.toBe(response);
      expect(response.bodyUsed).toBe(false);
    });

    it.each([403, 404, 500])("throws for a %d response", async (status) => {
      const cancel = vi.fn();
      stubFetch(
        new Response(new ReadableStream({ cancel }), {
          status,
          statusText: "Reason",
        }),
      );
      await expect(HTTPUtils.fetchOrThrow(url)).rejects.toThrow(
        `Failed to fetch '${url}': ${status} Reason`,
      );
      expect(cancel).toHaveBeenCalledOnce();
    });

    it.each([
      ["URL", new URL(url)],
      ["Request", new Request(url)],
    ])("names the URL of a %s in the error", async (_, input) => {
      stubFetch(new Response(null, { status: 404 }));
      await expect(HTTPUtils.fetchOrThrow(input)).rejects.toThrow(`'${url}'`);
    });

    it("passes the request on", async () => {
      const fetchMock = stubFetch(new Response());
      const init = { method: "HEAD", signal: new AbortController().signal };
      await HTTPUtils.fetchOrThrow(url, init);
      expect(fetchMock).toHaveBeenCalledExactlyOnceWith(url, init);
    });

    it("rejects with the reason of an aborted signal", async () => {
      const fetchMock = stubFetch(new Response());
      const reason = new Error("aborted");
      await expect(
        HTTPUtils.fetchOrThrow(url, { signal: AbortSignal.abort(reason) }),
      ).rejects.toBe(reason);
      expect(fetchMock).not.toHaveBeenCalled();
    });
  });
});
