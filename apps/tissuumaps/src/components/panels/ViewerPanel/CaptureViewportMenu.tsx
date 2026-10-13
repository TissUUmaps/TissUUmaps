import { CameraIcon, LoaderCircleIcon } from "lucide-react";
import { type RefObject, useEffect, useRef, useState } from "react";

import type { Dims } from "@tissuumaps/core";
import { drawViewerToCanvas } from "@tissuumaps/react";
import type { OpenSeadragonContext } from "@tissuumaps/render";

import { IconButton } from "@/components/common/icon-button";
import { useAlertDialog } from "@/components/dialogs/AlertDialog/hooks";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { downloadBlob } from "@/lib/downloadBlob";
import { sanitizeFileName } from "@/lib/sanitizeFileName";
import { useProjectStore } from "@/stores/project";

/** Resolutions of a capture, relative to the screen */
const captureScales = [1, 2, 3, 4];

export type CaptureViewportMenuProps = {
  viewerRef: RefObject<OpenSeadragonContext | null>;
  className?: string;
};

export function CaptureViewportMenu({
  viewerRef,
  className,
}: CaptureViewportMenuProps) {
  const projectName = useProjectStore((state) => state.name);
  const alert = useAlertDialog();
  const [capturing, setCapturing] = useState(false);
  // in canvas pixels, read when the menu opens to show the size of each capture
  const [screenSize, setScreenSize] = useState<Dims | null>(null);

  const abortControllerRef = useRef<AbortController | null>(null);
  useEffect(() => () => abortControllerRef.current?.abort(), []);

  const capture = async (scale: number) => {
    const context = viewerRef.current;
    if (context === null) {
      return;
    }
    const abortController = new AbortController();
    abortControllerRef.current = abortController;
    setCapturing(true);
    try {
      const canvas = await drawViewerToCanvas(
        context,
        context.getPixelDensityRatio() * scale,
        { signal: abortController.signal },
      );
      const image = await new Promise<Blob | null>((resolve) =>
        canvas.toBlob(resolve, "image/png"),
      );
      abortController.signal.throwIfAborted(); // toBlob does not take a signal
      if (image === null) {
        throw new Error("Cannot encode the capture as PNG.");
      }
      downloadBlob(image, `${sanitizeFileName(projectName)}.png`);
    } catch (error) {
      if (!abortController.signal.aborted) {
        console.error("Failed to capture the viewport", error);
        void alert({
          title: "Cannot capture the viewport",
          body: error instanceof Error ? error.message : String(error),
        });
      }
    } finally {
      abortControllerRef.current = null;
      setCapturing(false);
    }
  };

  if (capturing) {
    return (
      <IconButton
        label="Cancel capture"
        className={className}
        onClick={() => abortControllerRef.current?.abort()}
      >
        <LoaderCircleIcon className="animate-spin" />
      </IconButton>
    );
  }
  return (
    // not modal: the viewer stays usable while the menu is open
    <DropdownMenu
      modal={false}
      onOpenChange={(open) => {
        const context = viewerRef.current;
        if (open && context !== null) {
          const { width, height } = context.getContainerSize();
          const pixelDensityRatio = context.getPixelDensityRatio();
          setScreenSize({
            width: width * pixelDensityRatio,
            height: height * pixelDensityRatio,
          });
        }
      }}
    >
      <DropdownMenuTrigger
        render={<IconButton label="Capture viewport" className={className} />}
      >
        <CameraIcon />
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="w-56 tabular-nums">
        {captureScales.map((scale) => (
          <DropdownMenuItem key={scale} onClick={() => void capture(scale)}>
            {scale}×
            {screenSize !== null &&
              ` · ${Math.round(screenSize.width * scale)} × ${Math.round(screenSize.height * scale)} px`}
          </DropdownMenuItem>
        ))}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
