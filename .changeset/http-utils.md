---
"@tissuumaps/core": minor
---

New `HTTPUtils.fetchIfExists`, which works like `fetch` but resolves to `null` if the server answers that the file is missing (see `HTTPUtils.missingStatuses`). New `HTTPUtils.fetchOrThrow`, which works like `fetch` but throws for every error response.
