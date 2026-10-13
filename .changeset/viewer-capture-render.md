---
"@tissuumaps/render": minor
---

Add `OpenSeadragonContext.setPixelDensityRatio`, which redraws the viewer at another pixel density ratio, and `OpenSeadragonContext.getPixelDensityRatio`. The WebGL canvas is limited to the largest size the GPU can draw to instead of 4096 pixels.

Breaking: `WebGLContext.resizeCanvas` takes the pixel density ratio as its third argument.
