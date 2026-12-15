import { NgffImage } from "ome-zarr.js";
import { afterEach, describe, expect, it, vi } from "vitest";
import * as zarr from "zarrita";

import { openOMEZarr } from "./openOMEZarr";

// omezarr-tilesource needs a browser, as it imports OpenSeadragon; it loads
// images with ome-zarr.js in the same way
const loadOMEZarr = vi.hoisted(() => vi.fn());
vi.mock("omezarr-tilesource", () => ({ OMEZarrTileSource: { loadOMEZarr } }));

const url = "https://data.example/image.zarr";

const multiscales = [
  {
    version: "0.4",
    axes: [{ name: "y" }, { name: "x" }],
    datasets: [{ path: "0" }],
  },
];

/** A Zarr v2 image whose array has no attributes and no chunks */
const v2Files = {
  ".zgroup": { zarr_format: 2 },
  ".zattrs": { multiscales },
  "0/.zarray": {
    zarr_format: 2,
    shape: [1, 2],
    chunks: [1, 2],
    dtype: "|u1",
    compressor: null,
    fill_value: 7,
    order: "C",
    filters: null,
  },
};

/** A Zarr v3 image whose array has no chunks */
const v3Files = {
  "zarr.json": {
    zarr_format: 3,
    node_type: "group",
    attributes: { ome: { version: "0.5", multiscales } },
  },
  "0/zarr.json": {
    zarr_format: 3,
    node_type: "array",
    shape: [1, 2],
    data_type: "uint8",
    chunk_grid: { name: "regular", configuration: { chunk_shape: [1, 2] } },
    chunk_key_encoding: { name: "default", configuration: { separator: "/" } },
    fill_value: 7,
    codecs: [{ name: "bytes" }],
    attributes: {},
  },
};

/** Stubs `fetch` to serve an image, forbidding missing files */
function serveImage(files: Record<string, unknown>) {
  vi.stubGlobal("fetch", (request: Request) => {
    const file = files[request.url.slice(`${url}/`.length)];
    return Promise.resolve(
      file !== undefined
        ? new Response(JSON.stringify(file))
        : new Response(null, { status: 403 }),
    );
  });
}

describe("openOMEZarr", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    loadOMEZarr.mockReset();
  });

  it.each([
    ["v2", v2Files],
    ["v3", v3Files],
  ])(
    "opens a %s image from a server that forbids missing files",
    async (_, files) => {
      serveImage(files);
      loadOMEZarr.mockImplementation(async (store: string | zarr.Readable) => {
        const image = await NgffImage.load(store);
        return { image, arrays: [await image.openArray("0")] };
      });
      const { loaded, url: loadedUrl, zip } = await openOMEZarr(url);
      expect(loadedUrl).toBe(url);
      expect(zip).toBe(false);
      // a missing chunk holds the fill value
      const { data } = await zarr.get(loaded.arrays[0]!);
      expect(data).toEqual(new Uint8Array([7, 7]));
    },
  );

  it("opens a zipped image from its URL", async () => {
    const zipUrl = "https://data.example/image.ozx";
    await expect(openOMEZarr(zipUrl)).resolves.toMatchObject({
      url: zipUrl,
      zip: true,
    });
    expect(loadOMEZarr).toHaveBeenCalledExactlyOnceWith(zipUrl, true, {
      signal: undefined,
    });
  });
});
