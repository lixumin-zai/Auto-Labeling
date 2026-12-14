import { useEffect, useState } from "react";

export function useAnnotationLink(imageId: string | undefined, tool: string) {
  const [canvasHover, setCanvasHover] = useState<string | null>(null);
  const [cardTargets, setCardTargets] = useState<string[]>([]);
  const [canvasPick, setCanvasPick] = useState<{ id: string } | null>(null);

  useEffect(() => {
    setCanvasHover(null);
    setCardTargets([]);
    setCanvasPick(null);
  }, [imageId, tool]);

  function cardEvents(ids: string[]) {
    return {
      onPointerEnter: () => setCardTargets(ids),
      onPointerLeave: () => setCardTargets([]),
      onClickCapture: () => setCardTargets([]),
    };
  }

  return { canvasHover, setCanvasHover, cardTargets, cardEvents, canvasPick, setCanvasPick };
}

export type AnnotationLink = ReturnType<typeof useAnnotationLink>;
