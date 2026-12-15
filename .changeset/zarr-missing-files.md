---
"@tissuumaps/storage": patch
---

Zarr tables, OME-Zarr images and labels, and SpatialData stores can now be read from servers that answer Forbidden (403) or Gone (410) instead of Not Found (404) for missing files, such as object stores that do not allow listing.
