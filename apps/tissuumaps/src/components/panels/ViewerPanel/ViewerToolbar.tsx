import { HouseIcon } from "lucide-react";
import type { RefObject } from "react";

import type { OpenSeadragonContext } from "@tissuumaps/render";

import { IconButton } from "@/components/common/icon-button";
import { Separator } from "@/components/ui/separator";
import { cn } from "@/lib/utils";

import { CaptureViewportMenu } from "./CaptureViewportMenu";
import { ColorbarsToggle } from "./ColorbarsToggle";
import { InteractionModeMenu } from "./InteractionModeMenu";
import { NavigatorToggle } from "./NavigatorToggle";
import { PointSizePopover } from "./PointSizePopover";
import { ScalebarToggle } from "./ScalebarToggle";

/**
 * Whether the toolbar shows the interaction mode menu
 *
 * Hidden until drawing is linked with actions.
 */
const interactionModeMenuShown = false;

export type ViewerToolbarProps = {
  viewerRef: RefObject<OpenSeadragonContext | null>;
  className?: string;
};

export function ViewerToolbar({ viewerRef, className }: ViewerToolbarProps) {
  return (
    <div
      role="group"
      aria-label="Viewer controls"
      className={cn(
        "m-2 flex items-center gap-1 rounded-xl border border-border bg-background p-1 shadow-lg",
        className,
      )}
    >
      {interactionModeMenuShown && (
        <>
          <InteractionModeMenu />
          <Separator orientation="vertical" className="mx-0.5" />
        </>
      )}
      <IconButton
        label="Reset view"
        onClick={() => viewerRef.current?.resetViewport()}
      >
        <HouseIcon />
      </IconButton>
      <PointSizePopover />
      <CaptureViewportMenu viewerRef={viewerRef} />
      <Separator orientation="vertical" className="mx-0.5" />
      <NavigatorToggle />
      <ScalebarToggle />
      <ColorbarsToggle />
    </div>
  );
}
