import { afterEach, describe, expect, it, vi } from "vitest";

import type { HierarchicalStoreArray } from "../HierarchicalStore";
import type { ZarrStore } from "./ZarrStore";
import { openZarr } from "./openZarr";

type FakeFile = { kind: "file"; name: string; getFile: () => Promise<File> };
type FakeDir = {
  kind: "directory";
  name: string;
  getDirectoryHandle: (name: string) => Promise<FakeDir>;
  getFileHandle: (name: string) => Promise<FakeFile>;
};

const encoder = new TextEncoder();
const tableAttrs = { "encoding-type": "anndata" };

function toJson(value: unknown): Uint8Array<ArrayBuffer> {
  return encoder.encode(JSON.stringify(value));
}

/**
 * Writes a Zarr v3 store with its metadata consolidated in the root
 * `zarr.json`, holding an int32 array `x` in the given group
 *
 * @returns The files of the store, by path below the store root
 */
function writeStore(group: string): Map<string, Uint8Array<ArrayBuffer>> {
  const files = new Map<string, Uint8Array<ArrayBuffer>>();
  const metadata: Record<string, unknown> = {};
  const writeNode = (path: string, node: unknown) => {
    metadata[path] = node;
    files.set(`/${path}/zarr.json`, toJson(node));
  };
  const parts = group.split("/");
  for (let i = 1; i <= parts.length; i++) {
    writeNode(parts.slice(0, i).join("/"), {
      zarr_format: 3,
      node_type: "group",
      attributes: i === parts.length ? tableAttrs : {},
    });
  }
  writeNode(`${group}/x`, {
    zarr_format: 3,
    node_type: "array",
    shape: [3],
    data_type: "int32",
    chunk_grid: { name: "regular", configuration: { chunk_shape: [3] } },
    chunk_key_encoding: { name: "default", configuration: { separator: "/" } },
    fill_value: 0,
    codecs: [{ name: "bytes", configuration: { endian: "little" } }],
    attributes: {},
  });
  files.set(
    `/${group}/x/c/0`,
    new Uint8Array(new Int32Array([1, 2, 3]).buffer),
  );
  files.set(
    "/zarr.json",
    toJson({
      zarr_format: 3,
      node_type: "group",
      attributes: {},
      consolidated_metadata: {
        kind: "inline",
        must_understand: false,
        metadata,
      },
    }),
  );
  return files;
}

/**
 * Writes a Zarr v2 store with its metadata consolidated the way spatialdata
 * writes it, under `zmetadata` without a leading dot, holding an int32 array
 * `x` in the given group
 *
 * @returns The files of the store, by path below the store root
 */
function writeV2Store(group: string): Map<string, Uint8Array<ArrayBuffer>> {
  const metadata: Record<string, unknown> = { ".zgroup": { zarr_format: 2 } };
  const parts = group.split("/");
  for (let i = 1; i <= parts.length; i++) {
    const path = parts.slice(0, i).join("/");
    metadata[`${path}/.zgroup`] = { zarr_format: 2 };
  }
  metadata[`${group}/.zattrs`] = tableAttrs;
  metadata[`${group}/x/.zarray`] = {
    zarr_format: 2,
    shape: [3],
    chunks: [3],
    dtype: "<i4",
    compressor: null,
    fill_value: 0,
    order: "C",
    filters: null,
  };
  return new Map([
    ...Object.entries(metadata).map(
      ([path, node]) => [`/${path}`, toJson(node)] as const,
    ),
    ["/zmetadata", toJson({ zarr_consolidated_format: 1, metadata })],
    [`/${group}/x/0`, new Uint8Array(new Int32Array([1, 2, 3]).buffer)],
  ]);
}

/**
 * Stubs `fetch` to serve the files of a store below a URL path
 *
 * @param statusOf - The status of a missing path, 404 by default
 */
function serveStore(
  storePath: string,
  files: Map<string, Uint8Array<ArrayBuffer>>,
  statusOf: (path: string) => number = () => 404,
) {
  const servedFiles = new Map(
    Array.from(files, ([path, bytes]) => [storePath + encodeURI(path), bytes]),
  );
  const fetchMock = vi.fn((request: Request) => {
    const path = new URL(request.url).pathname;
    const bytes = servedFiles.get(path);
    return Promise.resolve(
      bytes !== undefined
        ? new Response(bytes)
        : new Response(null, { status: statusOf(path) }),
    );
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

function makeDir(
  name: string,
  entries: Record<string, FakeFile | FakeDir>,
): FakeDir {
  const open = (
    entryName: string,
    kind: FakeFile["kind"] | FakeDir["kind"],
  ) => {
    const entry = entries[entryName];
    if (entry === undefined) {
      return Promise.reject(
        new DOMException(`${entryName} not found`, "NotFoundError"),
      );
    }
    if (entry.kind !== kind) {
      return Promise.reject(
        new DOMException(
          `${entryName} is a ${entry.kind}`,
          "TypeMismatchError",
        ),
      );
    }
    return Promise.resolve(entry);
  };
  return {
    kind: "directory",
    name,
    getDirectoryHandle: (entryName) =>
      open(entryName, "directory") as Promise<FakeDir>,
    getFileHandle: (entryName) => open(entryName, "file") as Promise<FakeFile>,
  };
}

/** Builds a directory holding files by path below it */
function makeDirTree(
  name: string,
  files: Map<string, Uint8Array<ArrayBuffer>>,
): FakeDir {
  const entries: Record<string, FakeFile | FakeDir> = {};
  const dirFiles = new Map<string, Map<string, Uint8Array<ArrayBuffer>>>();
  for (const [path, bytes] of files) {
    const [entryName = "", ...rest] = path.split("/").filter(Boolean);
    if (rest.length === 0) {
      const file = new File([bytes], entryName);
      entries[entryName] = {
        kind: "file",
        name: entryName,
        getFile: () => Promise.resolve(file),
      };
    } else {
      const subFiles =
        dirFiles.get(entryName) ?? new Map<string, Uint8Array<ArrayBuffer>>();
      subFiles.set(`/${rest.join("/")}`, bytes);
      dirFiles.set(entryName, subFiles);
    }
  }
  for (const [dirName, subFiles] of dirFiles) {
    entries[dirName] = makeDirTree(dirName, subFiles);
  }
  return makeDir(name, entries);
}

async function expectTable(store: ZarrStore): Promise<void> {
  expect(await store.get("")).toMatchObject({
    kind: "group",
    attrs: tableAttrs,
    keys: ["x"],
  });
  const array = (await store.get("x")) as HierarchicalStoreArray;
  expect(array.kind).toBe("array");
  expect(await array.read()).toEqual(new Int32Array([1, 2, 3]));
}

describe("openZarr", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("opens a group below the store root of a URL", async () => {
    serveStore("/data/sdata.zarr", writeStore("tables/adata"));
    await expectTable(
      await openZarr("https://example.org/data/sdata.zarr/tables/adata"),
    );
  });

  it("opens a store at the root of a host", async () => {
    serveStore("", writeStore("tables/adata"));
    await expectTable(await openZarr("https://example.org/tables/adata"));
  });

  it("decodes the group path but keeps the root URL encoded", async () => {
    const fetchMock = serveStore(
      "/my%20data/sdata.zarr",
      writeStore("tables/my table"),
    );
    await expectTable(
      await openZarr(
        "https://example.org/my%20data/sdata.zarr/tables/my%20table",
      ),
    );
    expect(fetchMock.mock.calls.map(([request]) => request.url)).toContain(
      "https://example.org/my%20data/sdata.zarr/zarr.json",
    );
  });

  it("walks past failures other than missing files", async () => {
    serveStore("/data/sdata.zarr", writeStore("tables/adata"), (path) =>
      path.startsWith("/data/sdata.zarr/tables/") ? 500 : 404,
    );
    await expectTable(
      await openZarr("https://example.org/data/sdata.zarr/tables/adata"),
    );
  });

  it.each([
    ["v2", writeV2Store],
    ["v3", writeStore],
  ])(
    "opens a %s store from a server that forbids missing files",
    async (_, write) => {
      serveStore("/data/sdata.zarr", write("tables/adata"), () => 403);
      await expectTable(
        await openZarr("https://example.org/data/sdata.zarr/tables/adata"),
      );
    },
  );

  it("rejects if no store has consolidated metadata", async () => {
    const files = writeStore("tables/adata");
    files.set(
      "/zarr.json",
      toJson({ zarr_format: 3, node_type: "group", attributes: {} }),
    );
    serveStore("/data/sdata.zarr", files);
    const promise = openZarr(
      "https://example.org/data/sdata.zarr/tables/adata",
    );
    await expect(promise).rejects.toThrow(
      "No Zarr store with consolidated metadata",
    );
    await expect(promise).rejects.toMatchObject({
      cause: expect.any(Error) as unknown,
    });
  });

  it("opens a group below the store root of a workspace path", async () => {
    const workspace = makeDir("", {
      "sdata.zarr": makeDirTree("sdata.zarr", writeStore("tables/adata")),
    }) as unknown as FileSystemDirectoryHandle;
    await expectTable(
      await openZarr("/sdata.zarr/tables/adata", { workspace }),
    );
  });

  it("rejects with the reason of an aborted signal", async () => {
    const fetchMock = serveStore(
      "/data/sdata.zarr",
      writeStore("tables/adata"),
    );
    const controller = new AbortController();
    const reason = new Error("aborted");
    controller.abort(reason);
    await expect(
      openZarr("https://example.org/data/sdata.zarr/tables/adata", {
        signal: controller.signal,
      }),
    ).rejects.toBe(reason);
    expect(fetchMock).not.toHaveBeenCalled();
  });
});
