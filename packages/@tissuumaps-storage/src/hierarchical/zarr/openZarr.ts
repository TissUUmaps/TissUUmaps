import { SourceUtils } from "@tissuumaps/core";

import { ZarrStore } from "./ZarrStore";
import { ZarrUtils } from "./ZarrUtils";

/**
 * Opens the Zarr store a data source points to
 *
 * The source may point at a group inside a store, such as the `tables/<name>`
 * of a SpatialData store, whose consolidated metadata lives at the store root.
 * The source and then each of its ancestors are tried as the store root; the
 * path below the first one that opens becomes the root of the table.
 *
 * See {@link ZarrUtils.createStore} for how URLs and directories in the open
 * workspace are read.
 *
 * @param normalizedSource - The normalized source of the data source to open
 * @param options - `signal` aborts the load; `workspace` is the directory
 * handle of the open workspace, required for workspace-relative sources
 * @returns The store, rooted at the group the source points to
 * @throws Error if neither the source nor any of its ancestors opens as a
 * Zarr store with consolidated metadata; the failure at the source itself is
 * the cause, as the ancestors are only tried on its behalf
 */
export async function openZarr(
  normalizedSource: string,
  options?: {
    signal?: AbortSignal;
    workspace?: FileSystemDirectoryHandle | null;
  },
): Promise<ZarrStore> {
  const { signal, workspace = null } = options ?? {};
  signal?.throwIfAborted();
  let rootSource = normalizedSource;
  const groupSegments: string[] = [];
  let sourceError: unknown;
  for (;;) {
    try {
      const resolvedRootSource = await SourceUtils.resolveSourceDirectory(
        rootSource,
        workspace,
        { signal },
      );
      const store = ZarrUtils.createStore(resolvedRootSource);
      return await ZarrStore.open(store, groupSegments.join("/"), { signal });
    } catch (error) {
      signal?.throwIfAborted();
      sourceError ??= error;
    }
    const parent = SourceUtils.getParentSource(rootSource);
    if (parent === null) {
      break;
    }
    rootSource = parent.parentSource;
    groupSegments.unshift(parent.name);
  }
  let message = `No Zarr store with consolidated metadata found at '${normalizedSource}' or above it`;
  if (!SourceUtils.isWorkspacePath(normalizedSource)) {
    message += ", or access to it was denied";
  }
  throw new Error(message, { cause: sourceError });
}
