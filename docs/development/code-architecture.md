---
sidebar_position: 2
---

# Code architecture

This project is structured as a pnpm monorepo as follows:

```
- apps
  - tissuumaps           # The TissUUmaps React application
- docs                   # User and developer documentation
- packages
  - @tissuumaps-core     # The TissUUmaps JavaScript library (models, storage interfaces, types, utilities)
  - @tissuumaps-render   # Rendering backends (OpenSeadragon, WebGL, SVG)
  - @tissuumaps-storage  # Officially supported data providers and project providers
  - @tissuumaps-plugins  # Officially supported TissUUmaps plugins
  - @tissuumaps-react    # The TissUUmaps viewer (React component)
- patches                # pnpm patches of dependencies
- scripts                # Release scripts
```

Each package's `exports` point at its build output in `dist`. During
development, packages are resolved to their TypeScript sources instead, via a
private `tissuumaps-development` export condition: `customConditions` in `tsconfig.base.json`
for TypeScript (and thus for editor navigation), and `resolve.conditions` /
`ssr.resolve.conditions` in the Vite configs for Vite and Vitest. So that
published packages contain nothing monorepo-specific, `publishConfig.exports`
replaces `exports` on publishing with a copy that lacks the condition; keep the
two in sync.

The Vite configs add that condition only when the mode is not `production`, so
that production builds go through each package's `exports` and `dist` — the very
graph that is published — instead of silently bypassing it. Production builds of
the application therefore require the packages to be built first, which the
topologically ordered `pnpm run build` takes care of.

The application is built into a single HTML file with relative URLs (`vite-plugin-singlefile` sets a relative base), so that the same build runs under any path: a versioned subpath on GitHub Pages, or a downloaded release opened from anywhere. Its version and repository URL are injected at build time from `apps/tissuumaps/package.json` (`__APP_VERSION__` and `__APP_REPOSITORY_URL__`, declared in `src/vite-env.d.ts`) for use by the user interface.

The following diagram outlines the dependency structure among packages and the TissUUmaps application:

```mermaid
flowchart BT
    core["@tissuumaps/core"]

    render["@tissuumaps/render"]
    render --> core

    viewer["@tissuumaps/react"]
    viewer --> core
    viewer --> render

    storage["@tissuumaps/storage"]
    storage --> core

    plugins["@tissuumaps/plugins"]
    plugins --> core

    tissuumaps["TissUUmaps"]
    tissuumaps --> core
    tissuumaps --> render
    tissuumaps --> storage
    tissuumaps --> plugins
    tissuumaps --> viewer
```

Packages declare their `@tissuumaps/*` dependencies as peer dependencies; only the application bundles them. More generally, each package's Vite build externalizes the dependencies and peer dependencies in its `package.json`, including their subpaths, and bundles everything else, such as packages that are only `devDependencies`.

## @tissuumaps/core

### Model

Models are implemented using a factory pattern. Each entity `X` consists of four parts, all exported from the same module: a `RawX` interface describing the serialized form (with optional fields), an `X` type describing the in-memory form (in which those optional fields are required, defaulting to `xDefaults`), the `xDefaults` constant holding those defaults, and a `createX()` factory that converts a `RawX` into an `X`:

```ts
export const imageDefaults = { ... } as const satisfies Partial<RawImage>;
export interface RawImage { ... }
export type Image = { ... };
export function createImage(rawImage: RawImage): Image { ... }
```

A field set to `undefined` gets its default, like a missing field.

IDs must not contain `:`, which joins an ID with a name in keys like `${tableId}:${column}`.

Data sources are carried as authored: the model only guarantees the base `DataSource` shape (`type`, and optionally `source`). Provider-specific defaults are not part of the model; the responsible data provider applies them in `normalize()` (see below).

Most data model properties can be either "simple properties" or of a concrete `Config` type. Concrete `Config` types are union types of one or more of the specific `ConstantConfig` (single uniform value), `FromConfig` (reference to a table column holding values), `GroupByConfig` (reference to a categorical table column holding group names), or `RandomConfig` (pseudo-random value generation, drawn deterministically from the item ID and an optional `seed`) types. The active configuration source can be determined by the shared `source` property of the general `Config` type, or by checking type guards in the order listed here using `getActiveConfigSource`.

### Storage

The `storage` module defines the abstract data provider interfaces (`DataProvider`, `Data`, and their data type-specific variants). `Data` is specialized by what the data is: `ItemsData` for data that enumerates its items and addresses them by ID (points, shapes, tables) and `RasterData` for tiled, multi-resolution rasters (images, labels). `DataProvider` is specialized by the data source instead: `AnnotatedDataProvider` opens an `AnnotatedDataSource` (labels, points, shapes), whose items a referenced table may annotate, and receives that table's data in `load()`. A data provider (e.g. a specific points data provider) creates data accessors (e.g. for a point cloud), which give access to parts of the associated data (e.g. point coordinates for a specific dimension). Every data source carries a `type`, under which the responsible data provider is registered in the application state (`registerImageDataProvider(type, provider)` etc.) before data of that type can be accessed.

Data accessors hand their data out in fixed array types (see `types/arrays`): item IDs are either integers, held by an integer typed array or by 64-bit floats holding safe integers (`IDArray`), or strings, held by a plain array; numeric column values (`TableData.loadValues`) and raw tile values (`RasterData.getTileData`) are numeric typed arrays, other column values plain arrays (`TypedArrayOrArray`); histogram counts are plain number arrays. A plain `number[]` never crosses the storage API.

A data provider first `normalize()`s a data source: it applies the defaults and normalizes the `source` with `SourceUtils.normalizeSource`, which resolves it against the project source and the open workspace into an absolute URL or a workspace-relative path. No other field of a data source may be resolved as a path, so that moving a data source to another project only has to rewrite `source`. It then `load()`s the normalized data source into a `Data` accessor, resolving a workspace-relative path to a file or directory handle with `SourceUtils.resolveSource`. Data providers that accept only one kind use `SourceUtils.resolveSourceFile` or `SourceUtils.resolveSourceDirectory` instead. Accessor functions starting with `load...` are asynchronous; those starting with `get...` are synchronous. Concrete implementations live in `@tissuumaps/storage`.

Table data can describe its columns through optional methods. A query is what is typed to find a column; a column is the exact name that `resolveColumnQuery()` returns, which is saved and loaded. `getColumnSections()` returns the sections of the format (`TableColumnSection`): a section without subsections is a leaf, a set of columns searched as one by passing its `id` as `sectionId` to `suggestColumnQueries()`. `describeColumn()` returns the leaf and name of a column, and `mapColumn()` the column of another leaf below the same top-level section that holds the same entity (e.g. the same gene in another expression matrix). Names are for display only. `getColumnType()` declares column types that the values do not show (e.g. categorical numbers); `TableUtils.loadColumnType()` inspects the values otherwise. Sections come from the format (e.g. AnnData); other tables have none.

Data objects are added from a source, with optional help from the data providers: they can tell whether they support a source, read its name from its metadata, and prepare the data source before the data object is added, e.g. by adding a table that the data source then references. The app renders the `source` itself, so it is not part of any data provider's UI schema.

`ProjectProvider` is the project-level counterpart of `DataProvider`: a project provider reads whole projects of a format (`load`), writes them to a file (`toFile`), or both. It recognizes sources with `supports()`, and local files, within the workspace or not, by their `fileTypes`. It may also name a GET parameter (`urlParam`). A loaded project carries its data sources as authored, relative to the source the project provider reports. Project providers are registered in the application state (`registerProjectProvider(type, provider)`).

### Types

The `types` module holds the contracts shared between packages and the application: the state and action types of the four application stores (`types/stores`), the plugin contract (`Plugin`, `PluginRegistry`, `PluginStores` in `types/plugins`), and the OpenSeadragon and WebGL option types, along with generic array, geometry, interaction and callback types. `palettes.ts` holds the built-in color palettes.

### Utilities

Utilities are exclusively implemented as static classes. Utilities needed by more than one package live here. Core is layered below the other packages, so its utilities return plain inline object shapes rather than importing their types.

## @tissuumaps/render

This package contains the rendering backends and exposes the core TissUUmaps rendering functionality as an imperative API. It does not depend on React and can be used independently of `@tissuumaps/react`. There are three backends: OpenSeadragon (images and labels), WebGL 2 (points and shapes), and an SVG overlay (interactive shape drawing).

**Contexts** wrap the underlying rendering technology and manage shared low-level state:

- `OpenSeadragonContext` wraps an `OpenSeadragon.Viewer`, managing viewer options, animation handlers, world bounds, and the (asynchronous, FIFO-ordered) addition/removal of `OpenSeadragon.TiledImage` instances. `setPixelDensityRatio()` redraws the viewer at another pixel density ratio, e.g. for a high-resolution capture.
- `WebGLContext` wraps a `WebGL2RenderingContext`, providing helpers for creating programs, buffers, and textures, as well as canvas resizing at a given pixel density ratio. Context loss and restoration are handled by `@tissuumaps/react`.

**Renderers** track the state of the objects currently displayed and reconcile changes in the application state (layers, objects, attribute maps) with the rendering context via a `synchronize()` method:

- `OpenSeadragonImageRenderer` and `OpenSeadragonLabelsRenderer` extend `OpenSeadragonRendererBase`, managing one `OpenSeadragon.TiledImage` per channel of each rendered object (preceded by a backdrop tiled image for additively blended objects). Each renderer owns an invisible _anchor_ tiled image spanning its world bounds; its tiled images directly follow the anchor, which preserves the z-ordering between renderers sharing a viewer. The layers and objects to render are set by the synchronous `setModel()`, which applies the properties that tiled images take directly - layer and object transform, visibility and opacity, plus the channel view mode and active channel, channel visibility and opacity, and channel colors and contrast limits via the data transfers - to the existing tiled images right away, always reading them from the current model. `needsSynchronization()` tells whether the asynchronous `synchronize()` has to run: it does for a changed set or order of layers or objects (the draw order is the world-index order, which only a synchronization can change), a changed data source, and changed label configurations or edited group-to-value maps they reference; renames need neither. A synchronization that fails leaves the model unsynchronized, so that the next `setModel()` triggers another one.
- `WebGLPointsRenderer` loads individual point clouds into separate GPU buffers (one GPU buffer per point attribute), draws each point cloud in its own pass with its layer- and object-level properties (transform, point size factor, opacity and visibility) as uniforms, and tracks the state of the GPU buffers and their respective point clouds.
- `WebGLShapesRenderer` loads individual shape clouds into separate GPU data textures, draws each shape cloud in its own pass with its layer- and object-level properties (transform, opacity, visibility, and fill and stroke visibility) as uniforms, and tracks the state of the GPU data textures and their respective shape clouds.

  Both WebGL renderers extend `WebGLRendererBase` and expose `setModel()`, `needsSynchronization()`, `synchronize()` and `draw()` methods, plus the viewport and the render options as plain fields that the viewer assigns before redrawing. The layers and objects to render are set by the synchronous `setModel()`; `needsSynchronization()` tells whether the asynchronous `synchronize()` has to run for them, by comparing the model and the render options a synchronization depends on against those the last synchronization was based on: everything the renderers draw from a uniform is read from the current model on every draw, so changing a layer or object transform, opacity, visibility, point size factor, shape fill and stroke visibility or draw order takes effect on the next draw, without a reconciliation and without cancelling one that is in flight. The base class loads the objects of each layer, derives the draw order from the model on every draw, matches the rendered objects to the objects of the next synchronization (by layer, object, items and data source), synchronizes each object as soon as its own data has loaded (prepare it, then upload it in one synchronous block) and computes the layer/object opacity factor; the renderers own the GPU resources and implement the preparation, creation and update of one object, resolving the per-item properties and deciding which resources have to be rebuilt. Like the OpenSeadragon renderers, they take the inputs of a synchronization (tables, group-to-value maps and data loaders) as one context object, and a synchronization that fails leaves the model unsynchronized, so that the next `setModel()` triggers another one.

  The OpenSeadragon and WebGL renderers share this lifecycle, but not their structure: each base class keeps its own names and implements the shared logic itself, as the two technologies differ too much (e.g. in how the draw order is changed).

**Data transfers** recolor tiled images whose tiles carry values rather than colors: channels of image data implementing `getTileData()` (scaled between their contrast limits and multiplied with the channel color, see [Rendering](./rendering.md#images)) and label IDs (looked up in a per-object RGBA color table, with visibility and opacity folded into alpha). A `DataTransfer` is a `getTileData`/`transferValues` pair installed via `OpenSeadragonContext.updateTiledImageDataTransfer` and applied in a `tile-invalidated` handler. Transfers are kept per tile source, which also covers the navigator, and are compared by identity, so tiles are only recolored when the transfer changes. A change recolors the tiles in the viewport right away and every other cached tile once it is drawn again; tiles are recolored one at a time, yielding to the event loop in between, and recolorings made outdated by a newer change are abandoned.

**Resolvers** (`ColorResolver`, `SizeResolver`, `MarkerResolver`, `OpacityResolver`, `VisibilityResolver`) translate the model's `Config` types (constant, from-column, group-by, random) into per-item numeric values written into typed arrays for upload to the GPU. Each resolver also has a synchronous single-item counterpart (`resolve...WithoutTable`) that resolves an ID without loading any table data - constant and random sources exactly, from-column and group-by sources to the default value - which the labels renderer uses for labels that are not known up front (see [Rendering](./rendering.md#labels)), and a `resolveConstant...` counterpart that returns the one packed value of a constant configuration, which the points renderer supplies as a generic vertex attribute instead of a buffer (see [Rendering](./rendering.md#points)). `OrderResolver` resolves the order the points renderer draws items in from their order configuration (see [Rendering](./rendering.md#points)). The shapes renderer uses only the color, opacity and visibility resolvers.

`WebGLShapesRasterizer` constructs scanline data (edge lists and per-bin shape lists) on the CPU for the shapes fragment shader (see [Rendering](./rendering.md)). `SVGController` manages an SVG overlay for interactive shape drawing (rectangle, polygon, and freehand modes).

The package exports only the two contexts, the four renderers and `SVGController`; base classes, resolvers, the rasterizer and the `OpenSeadragonUtils`/`WebGLUtils` helper classes are internal. Table rows are looked up by item ID through `TableUtils` from `@tissuumaps/core`, both by the resolvers and by the renderers' per-item layer assignment; the map from ID to row is built at most once per table, and not at all when the IDs to look up are the table's own.

## @tissuumaps/storage

Data providers are implemented per format and data kind, and all providers of a format live in one directory named after the format: `tiff/` holds `TIFFImageDataProvider` and `TIFFLabelsDataProvider`, `parquet/` the table and the shapes provider. A format may also be virtual, such as `table/`, whose points are backed by a table of the project. A provider implementation consists of a concrete `DataSource` type with its `...DataSourceType` constant (the registration key), a concrete `DataProvider`, whose `load()` method takes the normalized data source and returns a concrete `Data` accessor, and that accessor, laid out as `XDataSource.ts`, `XDataProvider.ts` and `XData.ts`, where `X` names the format and the kind (`TIFFImage`, `ParquetShapes`). Each format directory is separately exported in the `package.json` and `vite.config.ts` files. Directories named after a format are singular; directories that group files of one kind are plural (`profiles/`, `workers/`), so the two cannot be confused.

The data source `type` is named after the format (`"tiff"`, `"parquet"`) and is unique per data kind only, as the application keeps one provider registry per kind: `"parquet"` is a table type and a shapes type. Where a plain format cannot be a data provider on its own, its interpretable variant is the provider, the directory and the type: a Zarr array without multiscales metadata is not an image, so images come from `OMEZarrImageDataProvider` in `ome-zarr/` with the type `"ome-zarr"`. Formats that share a container abstraction may be grouped in a family directory that holds their shared code, including abstract base providers and data classes; the format directories nest under it and remain the exported ones. The `hdf5/` and `zarr/` table providers nest under `hierarchical/`, which holds the `HierarchicalStore` interface over groups and arrays, the `HierarchicalTableReader` that lists and reads its columns, the `HierarchicalTableDataProviderBase` and `HierarchicalTableDataBase` both providers build on, the worker protocol of the HDF5 provider, and the family's `profiles/`.

Variants of a format that its plain form already reads are profiles. They live in the `profiles/` directory of the format (or of the family, when they apply to every format of it), one file per profile, and belong to the format rather than to a data kind: they are detected from the file, never registered and never a `type`, and any provider of the format may consult them. A stateful profile is an `XParser` class that is instantiated and holds what it reads. The TIFF profiles (`OMETIFFParser`, `QPTIFFParser`, `PlainTIFFParser`) are exclusive, so they share the `TIFFParser` interface, `findTIFFParser` tries them in detection order with the plain parser last, and both the image and the labels provider read the `TIFFStructure` the parser yields. A stateless profile is an `XUtils` class of static methods over the file's metadata; `AnnDataUtils` in `hierarchical/profiles/` decodes the AnnData encoding for the `hdf5` and `zarr` providers alike. `GeoParquetUtils` is additive (a file carries the GeoParquet and the pandas metadata at once), so it stays independent and the plain case is the worker's default path; the table provider takes the `[x]`/`[y]` coordinate columns it derives from point geometry columns, the shapes provider the polygons.

Conventions, single aspects of a format or a profile, follow the same shape: a dedicated file in the format directory when they apply to the format (`parquet/PandasMetadataUtils.ts` reads the pandas index column of any Parquet file), or inside the profile file when they apply to that profile only (the `bbox` ranges of GeoParquet columns in `GeoParquetUtils`), as an `XParser` when they hold state and as an `XUtils` otherwise.

Composite formats combine several formats into one dataset. SpatialData, for example, combines OME-Zarr images and labels, GeoParquet shapes, Parquet points, AnnData tables, and per-element transforms. Composite formats are not data providers but project providers: they read the layout of the dataset and return a project of data objects of the existing types. Project providers live in a directory named after their format as well (`tissuumaps/` for `.tm4` files), which is exported likewise.

Data providers convert what a file holds to the array types of the storage API (see [Storage](#storage)): 64-bit integers are read as 64-bit floats, and a value beyond the safe integer range fails the load rather than losing precision; numeric columns with missing values are read as floating-point typed arrays with `NaN` for a missing value; ID columns have to hold integers or strings without missing values, which fail the load (see `ArrayUtils.toIDArray` in `@tissuumaps/core`), and position columns are read as 32-bit floats.

Heavy parsing and decoding runs off the main thread: TIFF tiles, Parquet, GeoJSON and HDF5 in dedicated web workers (`tiff.worker.ts`, `parquet.worker.ts`, `geojson.worker.ts`, `hdf5.worker.ts`, inlined into the bundle), CSV via PapaParse's worker mode. The HDF5 worker lives as long as its table, as h5wasm reads the file synchronously and keeps it open; Zarr reads are asynchronous fetches and need no worker. Each worker keeps its own runner and message types; worker plumbing is not shared between formats. Workers convert what they read to the storage API's array types themselves, using the utilities of `@tissuumaps/core`, which therefore has to stay tree-shakable (no impure top-level code).

Format metadata belongs in the data provider: channel count, names, colors and contrast limits come from the file, not from the viewer. How the provider reads it is up to it. `OMEZarrImageDataProvider` goes through `OMEZarrTileSource`, `TIFFImageDataProvider` parses the IFDs itself.

## @tissuumaps/plugins

Each plugin has its own dedicated directory and is separately exported in the `package.json` and `vite.config.ts` files. The application registers each plugin on startup, by listing it in `builtInPlugins` in `apps/tissuumaps/src/plugins.ts`. The plugin contract itself lives in `@tissuumaps/core` (see [Plugins](./plugins.md)).

## @tissuumaps/react

The TissUUmaps `Viewer` component uses an adapter pattern facilitated by the `ViewerAdapter` interface, which decouples rendering from any particular application state management. It makes use of custom hooks that each encapsulate one rendering backend from `@tissuumaps/render` (separation of concerns): `useOpenSeadragon` (image and labels renderers), `useWebGL` (points and shapes renderers, including WebGL context loss and restoration), and `useSVG` (interactive drawing overlay). The WebGL canvas element and the SVG overlay element are appended as children to the `viewer.canvas` div element (child of the `viewer.container` div element, parent of the `viewer.drawer.canvas` canvas element) to allow for proper compositioning, where `viewer` is the `OpenSeadragon.Viewer` instance. The WebGL renderers' bounds are fed back into the OpenSeadragon world bounds, so that points and shapes count towards the navigable area.

The package exports `Viewer`, `ViewerAdapter`, `ViewerControl`/`ViewerControlAnchor` for overlaying controls on the viewer, the `useViewportChange` hook, and `drawViewerToCanvas`, which draws a viewer with its controls onto a canvas, e.g. to capture it. A `Viewer` ref exposes the active `OpenSeadragonContext` (`null` until the viewer is ready), e.g. to call `resetViewport()`. Components inside the `Viewer` follow viewport changes with `useViewportChange`, outside of React state. Internally, the active `OpenSeadragonContext` is exposed to descendant components via a React context (`OpenSeadragonContextProvider`), which is not part of the public API. The package is styling-agnostic and forwards `className` verbatim.

## TissUUmaps (tissuumaps)

In the TissUUmaps React app, absolute (`@/`) imports are used for imports across the source tree (e.g. `@/stores/project`, `@/components/ui/input`), while relative (`./`) imports are used within the same folder. There are no barrel files (`index.ts` re-exporting a folder's contents): the module that defines something is imported directly.

### App

`bootstrap` starts up the parts of the application that live outside of React, in this order:

1. It registers the built-in data providers and project providers (`data/providers.ts`).
2. It starts the data caches.
3. It starts the plugin registry and exposes it as `window.tissuumaps` (`plugins.ts`).
4. It registers the plugins shipped in `@tissuumaps/plugins` (`enableBuiltInPlugins` in `plugins.ts`).
5. It marks the project open as soon as the project has a source or data.
6. It collapses the expanded objects of the panels whenever another project is loaded or the project is closed, i.e. whenever the project store's `instanceId` changes.
7. It forgets the project's file whenever the workspace changes, as the project can no longer be saved back to it.
8. It _starts_ loading the initial projects (see [Project I/O](#project-io)).
9. It dispatches a `tissuumaps-loaded` event on `window` (`events.ts`), after which other plugins register themselves (see [Plugins](./plugins.md)).

`bootstrap` returns a teardown function, which is invoked on hot module replacement. The teardown cancels loading the initial projects, stops forgetting the project's file, collapsing its expanded objects and marking it open, and stops the registry and the caches, in that order.

`App` lays out the built-in panels and the plugin panels (`usePluginPanels`) with Dockview, wrapped in the `DialogProvider`, and keeps Dockview's active panel in sync with the app store's `activePanelId` in both directions (`useActivePanelSync`).

### Project I/O

`data/io/project.ts` holds the project I/O, which is generic over the project providers. A project is loaded from a URL, or from a local file or directory. A local file or directory within the workspace is loaded through its workspace path. The loaded project is then either opened, replacing the open project, or merged into it. Merging resolves the merged project's relative sources against where it was loaded from. It rejects the project as a whole if one of its IDs is taken, and ignores its project-level settings. Downloading writes the project with a project provider. Saving writes it to a file in the workspace, rewriting its sources relative to that file, which is then kept as the file the project is saved to. Saving to the same file leaves its sources unchanged. Either way, only the project's own properties are written, so that no other store state is saved. The project as last loaded or saved is kept in the project store, and a part that differs from it by reference has unsaved changes.

The module also finds the project providers for a source or a local file, and keeps the project GET parameters in sync. Opening a project from a URL replaces them, and importing one from a URL appends a parameter if the open project came from them or has no data yet. Opening anything else clears them. This way, a reload reproduces what came from URLs. On startup, the first GET parameter of a project provider opens a project, and the following ones import projects, in order. Without such parameters, `project.tm4` is opened.

The project panel's actions and drops pick the project provider automatically. If several match, or none does and more than one can load projects, the user chooses one.

### Plugin registry

`plugins.ts` owns the plugin lifecycle described on the [Plugins](./plugins.md) page: registering sets a plugin up, mounting and unmounting (on request, through the plugins menu and the panel's close button) show and hide its user interface, and unregistering tears it down. It is the only writer of the app store's `plugins`, where it keeps just each plugin's name, whether it can be mounted, and the container element of its user interface while it is mounted, so that Immer never freezes anything the plugin owns; the plugin objects and their unmount and teardown callbacks are kept in a module-level map. `loadPluginFromURL` and `loadPluginFromFile` load third-party plugins as ES modules with `import()`, a local file through a `blob:` URL, and register their default export. `startPluginRegistry()` returns a teardown that unregisters all plugins.

### Hooks

Where possible and useful, React `useEffect` and `useCallback` hooks are encapsulated using custom hooks. Generic, feature-independent hooks live in `src/hooks` (e.g. `useDraftState`, `useLatestCallback`); the hooks through which components and renderers access the data caches live in `src/data/hooks` (e.g. the per-type data hooks `useImageData`, `useTableData`, ... in `useData.ts`); feature-specific hooks are colocated in the feature folder they serve.

### Components

The user interface is built primarily using TailwindCSS, shadcn/ui, Base UI components, and the Dockview layout manager.

Components are structured as follows:

- `app` - application-level components that are only used by `App` itself
- `common` - custom low-level components that are commonly reused throughout the codebase
- `controls` - application-specific components ("controls") used across panels and widgets
- `dialogs` - dialogs that are opened imperatively, e.g. alerts, and the provider that shows them
- `jsonforms` - the JSON Forms renderer set of the data source configuration forms: `renderers.ts` and `cells.ts` register the controls, layouts and cells in the `controls`, `layouts` and `cells` folders, named after the JSON Forms concepts (unrelated to the `controls` category above)
- `panels` - high-level UI building blocks (layout components) that are used as Dockview panels
- `ui` - shadcn/ui components, adapted to the application as needed (be careful when updating!)
- `widgets` - widgets used across panels (e.g. configuration widgets); a widget is a self-contained section of a panel that edits one aspect of an object, and widgets used by a single panel live in that panel's folder instead

A feature component lives in a PascalCase folder named after the component (e.g. `components/panels/ImagesPanel`), with an `index.tsx` that _is_ the component (not a re-export). Everything that belongs to the feature sits next to it as flat files named by role, e.g. `hooks.ts`, `adapter.ts`, `category.ts`, sub-components such as `ImageSettingsWidget.tsx`, and feature hooks such as `useGroupColumn.tsx`; a sub-feature of its own (e.g. `ProjectPanel/LayersWidget`) is a nested PascalCase folder following the same rule. There are no `types.ts`/`utils.ts` grab-bags. Anything with behavior (dialogs, providers, widgets, panels) follows this rule, even if it sits right next to `ui`. Only `ui` and `common` consist of flat, kebab-case single files (e.g. `ui/button.tsx`), as they are shadcn-style wrappers over `@base-ui/react`. `jsonforms` is laid out by JSON Forms concept instead (see above), as its renderers and cells are registered as sets rather than imported individually.

A React context is split into two files: `context.ts` holds the context object and its hook (`createContext`/`useContext` only), and `ContextProvider.tsx` holds the provider component, so that the hook can be imported without pulling in the provider's dependencies.

The points, labels and shapes panels show a Settings box (`widgets/SettingsWidget`, with one `<Kind>SettingsWidget` per panel that knows which properties it writes) to pick a column of the object's table and the properties that follow it. It saves nothing of its own: the choice is the `groupBy` or `from` configuration of each property, which the box reads back (`readFollowedColumn`) only as a column type the property can follow, so that values per category from the group table stay there. The other settings of the object are in `<Kind>AdvancedSettingsWidget`, under "Advanced" in the box.

### State management

Four separate Zustand vanilla stores are used, one per file in `src/stores`, all typed in `@tissuumaps/core` (`types/stores`) so that plugins can consume them:

- `appStore` - transient application state: workspace, whether a project is open, interaction mode, registered data providers, project providers and plugins
- `dataStore` - derived state: a data reference (`DataRef`) per project object, reconciled by the data caches (see below); treat as read-only
- `projectStore` - the open project (layers, images, labels, points, shapes, tables, maps, render options), where it was loaded from, the file it is saved to, and the project as last loaded or saved
- `settingsStore` - user settings, persisted across sessions

Components subscribe with one narrow selector per field (e.g. `useProjectStore((s) => s.name)`) rather than selecting whole objects, so that they only re-render when the value they use changes.

All stores use the `devtools` middleware in development builds; `settingsStore` additionally uses the `persist` middleware. The immer middleware is used to perform immutable updates, with support for Maps and Sets enabled (`enableMapSet()` runs at module scope in `stores/zustand.ts`, which every store module imports, as stores are created - and rehydrated, in the case of `settingsStore` - while their module is being evaluated). Because immer rejects a recipe that both returns a value and mutates its draft, store actions must use a block body (`set((draft) => { draft.x = y; })`), never an expression body.

### Data caches

Loading and unloading of data is not driven by imperative actions. Instead, the caches in `data/cache` own every opened `Data` instance and publish their state to `dataStore`: there is one cache per data type, `tableDataCache` and `imageDataCache` (`DataCache`) as well as `labelsDataCache`, `pointsDataCache` and `shapesDataCache` (`AnnotatedDataCache`, which additionally resolves the table referenced by its data source).

Two separate mechanisms drive the caches:

- **Loading happens on demand**: `DataCache.load()` creates the cache entry for an object if necessary and subscribes to its ongoing load. Renderers call it through the per-type loaders of `useDataLoader` (`useImageDataLoader`, `useTableDataLoader`, ...). Components use the per-type hooks of `useData` instead (`useImageData`, `useTableData`, ...), which claim the data for as long as the component is mounted but read it back from `dataStore` rather than holding on to it themselves — so that a component never keeps using data whose entry the cache has meanwhile discarded. A load that all of its callers have aborted is cancelled again, and its entry discarded (see below). Hidden images, labels, points and shapes are loaded only on first view: the viewer hands them to the renderers only once they have a `DataRef`, and the data hooks start no load for them.
- **Unloading is reconciled from state**: `startDataCaches()` (called from `bootstrap`) subscribes to `appStore` and `projectStore`, and every change re-runs `retainOnly()` on those caches whose inputs actually changed (the workspace, the project source, the registered data providers, or the project's objects). `retainOnly()` keeps entries that are still referenced and whose dependencies are unchanged, destroys all others, and never creates one. An entry that all of its objects have left is destroyed too: objects that resolve to its key but have not loaded it yet do not reference it, so nothing would ever reach it again. The one imperative exception is `release()`, called by the Unload action after hiding the object: it drops the object's reference, and destroys the entry once no object references it.

The caches are implemented as follows:

- Objects are grouped by an **entry key**, the deterministic stringification (`JSONUtils.stringify(..., { stable: true })`) of their data source after the data provider has applied its defaults and normalized its `source` (`DataProvider.normalize`). Objects whose data sources normalize to the same value therefore share one cache entry, and its data is loaded only once. Resolution is memoized per data source object in a `WeakMap`, keyed on the responsible data provider, the workspace and the project source - the three inputs of normalization. The project source is not an entry dependency of its own: it only reaches an entry through the normalized data source, and hence through the entry key. Normalization must not fail reconciliation, so a data source whose `normalize()` throws keeps its authored form for the purpose of the entry key, and the error surfaces as the load failure of its entry.
- Each entry records the **entry dependencies** it was created with (`makeEntryDependencies`): the data provider, the workspace (only for data sources whose normalized `source` is a workspace-relative path, so remote data sources are unaffected by workspace changes), and for annotated data the referenced table's load operation. An entry is reused only while those are unchanged, otherwise it is destroyed and recreated - with the objects of the destroyed entry carried over, since they all resolve to the recreated one as well, and would otherwise be left pointing at data that has just been destroyed. Creating an annotated data entry hence also creates the referenced table's entry, while reconciliation merely _peeks_ at existing table entries (the `peek` option) rather than creating them.
- Entry state is published per object as a `DataRef`, which is `loading` (with optional progress), `loaded` or `error`, and which also carries the entry's `promise`. The `onObjectDataRefsChanged` callback writes it into `dataStore`, while `onObjectDataRefsRemoved` reports the objects of an entry that was discarded because its load had been abandoned, which removes their data ref again. Entries destroyed by `retainOnly()` are not reported that way, since its caller reconciles the store from its return value instead.
- Concurrent loads of one entry share a single `SharedOperation`: the underlying operation runs once and progress is fanned out to all of its subscribers. The cache merely _observes_ the operation (`observe()`) to publish its progress and outcome, rather than subscribing to it, so that it does not keep an unwanted load alive. Only `load()` callers subscribe: once the last of them has aborted, the operation is abandoned — it is aborted, and its entry is discarded along with its data refs, so that a later `load()` starts over.
- A load that _fails_ is treated differently from one that is abandoned: the failure is kept and not retried, until the entry is destroyed or its dependencies change (see above). Only genuine failures are cached this way; an abandoned load leaves nothing behind.
- Annotated data entries subscribe to the load operation of their referenced table for the duration of their own load (`makeDataProviderLoadOptions`), and hand that subscription to the data provider as its `tableDataPromise`. A table is therefore kept loading for exactly as long as some annotated data load or some other consumer needs it: the last consumer of a table going away does not cancel a table load that an annotated data load still depends on, and abandoning such a load releases its claim on the table again.
- Cached data is handed out wrapped (`data/cache/wrappers`): the wrapper makes `close()` a no-op, since the cache owns the lifetime, and exposes `destroy()` instead, which closes the underlying data. After `destroy()`, the wrapper refuses all access to the destroyed data — accessing it throws, and the methods that deduplicate through a `SharedOperation` reject rather than starting a new one — so that a consumer still holding on to it fails loudly instead of reading data whose resources have already been released. The table, points and shapes wrappers also deduplicate concurrent `load...` calls per argument via `SharedOperation`, abort them on `destroy()`, and — unlike entries — do retry a failed one on the next call, since here the operation, not the data source, is what failed.
- The public API of `DataCache` consists of `load()` and `retainOnly()` only. Subclasses adapt its behavior through the protected `makeEntryDependencies()`, `resolveDataProvider()` and `makeDataProviderLoadOptions()` hooks, and reach into another cache's entries through the protected _static_ `DataCache.getEntry()` — static because protected instance members are not accessible through a reference typed as the base class, as is the case for the `tableDataCache` held by an `AnnotatedDataCache`.

## Documentation (docs)

The documentation is written in markdown for [Docusaurus](https://docusaurus.io/), which the [website](https://github.com/TissUUmaps/TissUUmaps.github.io) uses to render it. Diagrams are powered by Mermaid.

The API documentation for packages is generated into `docs/api/` by TypeDoc (`typedoc.json`), using `typedoc-plugin-markdown` and `typedoc-docusaurus-theme`. Links between pages are relative links to markdown files, so that they stay within the documentation's version on the website.

## Release scripts (scripts)

The release workflow (`.github/workflows/release.yaml`, see [Continuous delivery](./development-workflow.md#continuous-delivery)) runs dependency-free TypeScript scripts directly with Node.

`scripts/gha-publish-docs.ts` publishes a release's documentation to the website's `releases/<MAJOR.MINOR>/`: `release.json` with the released version, and `docs/` with the documentation.

- A release replaces its line's previous one.
- A release never replaces a higher version, or a stable version with a prerelease (e.g. `4.0.1-rc.1` after `4.0.0`). Every line thus holds its highest stable version, or its highest prerelease while it has no stable version.

All functions are exported, so that the tests (`scripts/*.test.ts`, `pnpm run test:scripts`) can import them without running the script.
