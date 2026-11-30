/** Small formatting helpers shared by the components. */

/** Seconds -> "1:05" (minutes:seconds), the way a video player writes a position. */
export function timecode(seconds: number): string {
  const total = Math.max(0, Math.round(seconds));
  const minutes = Math.floor(total / 60);
  return `${minutes}:${String(total % 60).padStart(2, "0")}`;
}

/** The moment a hit covers, e.g. "0:05 – 0:10". */
export function range(start: number, end: number): string {
  return `${timecode(start)} – ${timecode(end)}`;
}

export function seconds(value: number | null): string {
  return value === null ? "" : `${value.toFixed(1)} s`;
}

export function megabytes(bytes: number): string {
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}
