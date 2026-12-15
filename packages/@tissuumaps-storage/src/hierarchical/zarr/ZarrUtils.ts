// only this subpath: the fork ships TypeScript sources, and those of the other
// stores fail our type-checking
import FileSystemHandleStore from "@zarrita/storage/fs-handle";
import * as zarr from "zarrita";

import { HTTPUtils } from "@tissuumaps/core";

/** Utility methods for Zarr stores */
export class ZarrUtils {
  /**
   * Creates a store to read the Zarr files in a directory, without reading any
   *
   * A URL is read with fetch requests, a directory handle with
   * `FileSystemHandleStore`. Files that a server reports as missing (see
   * `HTTPUtils.missingStatuses`) are missing from the store; any other error
   * response fails the read.
   *
   * @param directory - The URL or handle of the directory
   * @returns The store
   */
  static createStore(
    directory: string | FileSystemDirectoryHandle,
  ): zarr.AsyncReadable {
    if (typeof directory !== "string") {
      return new FileSystemHandleStore(directory);
    }
    return new zarr.FetchStore(directory, {
      // FetchStore takes only Not Found (404) as missing, and fails for other errors
      fetch: async (request) =>
        (await HTTPUtils.fetchIfExists(request)) ??
        new Response(null, { status: 404 }),
    });
  }
}
