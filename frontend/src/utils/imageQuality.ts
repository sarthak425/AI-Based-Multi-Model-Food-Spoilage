/**
 * Non-blocking client-side RGB image quality diagnostics (resolution, brightness, blur).
 * Never modifies pixel buffers sent to the PyTorch ensemble.
 */

export interface ClientImageQualityWarning {
  code: string;
  message: string;
}

export async function inspectClientImageFile(file: File): Promise<ClientImageQualityWarning[]> {
  const warnings: ClientImageQualityWarning[] = [];
  if (typeof URL === "undefined" || typeof URL.createObjectURL !== "function") {
    return warnings;
  }

  return new Promise((resolve) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      try {
        if (img.naturalWidth < 224 || img.naturalHeight < 224) {
          warnings.push({
            code: "low_resolution",
            message: `Low resolution (${img.naturalWidth}x${img.naturalHeight} px < 224x224 px): upsampling may blur subtle spoilage texture.`,
          });
        }
        const canvas = document.createElement("canvas");
        canvas.width = 112;
        canvas.height = 112;
        const ctx = canvas.getContext("2d");
        if (ctx) {
          ctx.drawImage(img, 0, 0, 112, 112);
          const { data } = ctx.getImageData(0, 0, 112, 112);
          let sumLum = 0;
          let satCount = 0;
          const lum = new Float32Array(112 * 112);
          for (let i = 0; i < lum.length; i += 1) {
            const r = data[i * 4];
            const g = data[i * 4 + 1];
            const b = data[i * 4 + 2];
            const l = 0.299 * r + 0.587 * g + 0.114 * b;
            lum[i] = l;
            sumLum += l;
            if (l >= 250) satCount += 1;
          }
          const meanLum = sumLum / lum.length;
          if (meanLum < 45) {
            warnings.push({
              code: "dark_image",
              message: `Very dark image detected (mean luminance ${meanLum.toFixed(0)}/255). Use brighter even lighting.`,
            });
          } else if (meanLum > 225 || satCount / lum.length > 0.25) {
            warnings.push({
              code: "overexposed_image",
              message: `Overexposed highlights detected (${((satCount / lum.length) * 100).toFixed(0)}% saturated pixels). Reduce surface glare.`,
            });
          }
          // Fast discrete Laplacian variance on center 110x110 grid
          let lapSum = 0;
          let lapSq = 0;
          let count = 0;
          for (let y = 1; y < 111; y += 1) {
            for (let x = 1; x < 111; x += 1) {
              const idx = y * 112 + x;
              const lap = lum[idx - 112] + lum[idx + 112] + lum[idx - 1] + lum[idx + 1] - 4 * lum[idx];
              lapSum += lap;
              lapSq += lap * lap;
              count += 1;
            }
          }
          const meanLap = lapSum / count;
          const lapVar = lapSq / count - meanLap * meanLap;
          if (lapVar < 40) {
            warnings.push({
              code: "blurry_image",
              message: `Low image sharpness detected (edge variance ${lapVar.toFixed(1)}). Refocus closer to the food surface.`,
            });
          }
        }
      } catch {
        // Ignore canvas errors in restricted DOM environments
      } finally {
        URL.revokeObjectURL(url);
        resolve(warnings);
      }
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      resolve(warnings);
    };
    img.src = url;
  });
}
