import { afterEach, describe, expect, it, vi } from "vitest";

import { ZarrUtils } from "./ZarrUtils";

const url = "https://data.example/data.zarr";
const bytes = new Uint8Array([1, 2, 3, 4]);

/** Stubs `fetch` to answer every request with a new response */
function stubFetch(respond: (request: Request) => Response) {
  const fetchMock = vi.fn((request: Request) =>
    Promise.resolve(respond(request)),
  );
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

describe("ZarrUtils", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  describe("createStore", () => {
    it("reads the files below a URL", async () => {
      const fetchMock = stubFetch(() => new Response(bytes));
      const store = ZarrUtils.createStore(url);
      await expect(store.get("/a/zarr.json")).resolves.toEqual(bytes);
      expect(fetchMock.mock.calls[0]![0].url).toBe(`${url}/a/zarr.json`);
    });

    it("takes a forbidden file as missing", async () => {
      stubFetch(() => new Response("denied", { status: 403 }));
      const store = ZarrUtils.createStore(url);
      await expect(store.get("/zarr.json")).resolves.toBeUndefined();
      await expect(
        store.getRange!("/c/0", { offset: 0, length: 4 }),
      ).resolves.toBeUndefined();
      await expect(
        store.getRange!("/c/0", { suffixLength: 4 }),
      ).resolves.toBeUndefined();
    });

    it("rejects for a server error", async () => {
      stubFetch(() => new Response(null, { status: 500 }));
      const store = ZarrUtils.createStore(url);
      await expect(store.get("/zarr.json")).rejects.toThrow("500");
    });

    it("passes the abort signal on", async () => {
      const controller = new AbortController();
      const fetchMock = stubFetch(() => new Response(bytes));
      const store = ZarrUtils.createStore(url);
      await store.get("/zarr.json", { signal: controller.signal });
      const { signal } = fetchMock.mock.calls[0]![0];
      expect(signal.aborted).toBe(false);
      controller.abort();
      expect(signal.aborted).toBe(true);
    });

    it("reads the files of a directory handle", async () => {
      const directory = {
        kind: "directory",
        getFileHandle: (name: string) =>
          name === "zarr.json"
            ? Promise.resolve({
                kind: "file",
                name,
                getFile: () => Promise.resolve(new File([bytes], name)),
              })
            : Promise.reject(new DOMException(name, "NotFoundError")),
      } as unknown as FileSystemDirectoryHandle;
      const store = ZarrUtils.createStore(directory);
      await expect(store.get("/zarr.json")).resolves.toEqual(bytes);
      await expect(store.get("/.zgroup")).resolves.toBeUndefined();
    });
  });
});
