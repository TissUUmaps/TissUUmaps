import { domToCanvas } from "modern-screenshot";

import type { OpenSeadragonContext } from "@tissuumaps/render";

import { excludedFromCaptureAttribute } from "../ViewerControl/types";

/**
 * Draws a viewer, with its controls, onto a new canvas at another pixel
 * density ratio
 *
 * The viewer is redrawn at that ratio while it is drawn (see
 * `OpenSeadragonContext.setPixelDensityRatio`). Its
 * canvases are drawn, such as OpenSeadragon's and the WebGL canvas, and its
 * controls on top, except the navigator and the controls excluded from
 * captures (see `ViewerControlProps.excludedFromCapture`). The navigator is
 * hidden meanwhile, so that the controls next to it move into its place.
 *
 * @param context - The viewer's context, as exposed by the `Viewer` ref
 * @param pixelDensityRatio - Canvas pixels per screen-space pixel
 * @param options - Optional abort signal
 * @returns A promise that resolves with the canvas
 * @throws Error if the browser provides no 2D context for the canvas
 */
export async function drawViewerToCanvas(
  context: OpenSeadragonContext,
  pixelDensityRatio: number,
  options?: { signal?: AbortSignal },
): Promise<HTMLCanvasElement> {
  const { signal } = options ?? {};
  signal?.throwIfAborted();
  const { viewer } = context;
  const containerSize = context.getContainerSize();
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(containerSize.width * pixelDensityRatio);
  canvas.height = Math.round(containerSize.height * pixelDensityRatio);
  const canvasContext = canvas.getContext("2d");
  if (canvasContext === null) {
    throw new Error(
      `Cannot get a 2D context for a canvas of ${canvas.width} × ${canvas.height} pixels.`,
    );
  }
  // the viewer's background, which OpenSeadragon only covers where there is
  // content
  canvasContext.fillStyle = getComputedStyle(viewer.element).backgroundColor;
  canvasContext.fillRect(0, 0, canvas.width, canvas.height);

  const screenPixelDensityRatio = context.getPixelDensityRatio();
  try {
    await context.setPixelDensityRatio(pixelDensityRatio, { signal });
    // OpenSeadragon's canvas and the WebGL canvas, which the Viewer layers
    // into OpenSeadragon's canvas element
    const viewerCanvases =
      viewer.canvas.querySelectorAll<HTMLCanvasElement>(":scope > canvas");
    for (const viewerCanvas of viewerCanvases) {
      canvasContext.drawImage(viewerCanvas, 0, 0, canvas.width, canvas.height);
    }
  } finally {
    // without the signal: the ratio is restored after an abort too
    await context.setPixelDensityRatio(screenPixelDensityRatio);
  }
  signal?.throwIfAborted();

  // hidden rather than left out, as domToCanvas keeps the size of its
  // wrapper, and the controls next to it would not move into its place
  // only if visible: hiding a hidden navigator makes OpenSeadragon restore
  // it as hidden
  const navigatorVisible = viewer.navigator.isVisible();
  if (navigatorVisible) {
    viewer.navigator.setVisible(false);
  }
  let controls: HTMLCanvasElement;
  try {
    controls = await domToCanvas(viewer.element, {
      scale: pixelDensityRatio,
      style: { backgroundColor: "transparent" },
      filter: (node) =>
        node !== viewer.canvas &&
        !(
          node instanceof Element &&
          node.hasAttribute(excludedFromCaptureAttribute)
        ),
    });
  } finally {
    if (navigatorVisible) {
      viewer.navigator.setVisible(true);
    }
  }
  signal?.throwIfAborted(); // domToCanvas does not take a signal
  canvasContext.drawImage(controls, 0, 0, canvas.width, canvas.height);
  return canvas;
}
