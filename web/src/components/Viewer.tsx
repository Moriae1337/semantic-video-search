import { type CSSProperties, useEffect, useRef } from "react";

import type { SearchResult } from "../api";
import { range, timecode } from "../format";
import { CloseIcon } from "./Icons";

interface Props {
  result: SearchResult;
  rank: number;
  total: number;
  onClose: () => void;
  onStep: (delta: number) => void;
  /** Carries the caret position (which column was clicked) to CSS. */
  style?: CSSProperties;
}

/**
 * The expanded result: a full-width panel inside the grid, under the row that was clicked.
 *
 * `clip_url` ends in "#t=start,end", which most browsers honour on their own. The handlers below
 * enforce it anyway, so the clip starts and stops at the segment everywhere.
 */
export function Viewer({ result, rank, total, onClose, onStep, style }: Props) {
  const panel = useRef<HTMLDivElement>(null);
  const video = useRef<HTMLVideoElement>(null);
  const title = result.video_title ?? result.video_id;

  // Esc closes, arrows walk the results — unless the video has focus, where they seek.
  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      if (event.key === "Escape") {
        onClose();
        return;
      }
      if ((event.target as HTMLElement | null)?.tagName === "VIDEO") return;
      if (event.key === "ArrowLeft") onStep(-1);
      if (event.key === "ArrowRight") onStep(1);
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose, onStep]);

  // Bring the panel into view when it opens and when it moves to another row.
  useEffect(() => {
    panel.current?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }, [result.segment_id]);

  function clampToSegment() {
    const element = video.current;
    if (element && element.currentTime < result.start - 0.2) element.currentTime = result.start;
  }

  function stopAtEnd() {
    const element = video.current;
    if (element && element.currentTime >= result.end) element.pause();
  }

  function replayFromStart() {
    const element = video.current;
    if (element && element.currentTime >= result.end - 0.05) element.currentTime = result.start;
  }

  return (
    <div
      className="viewer"
      ref={panel}
      style={style ?? {}}
      role="region"
      aria-label={`Result ${rank}: ${title}`}
    >
      <div className="viewer__stage">
        {result.clip_url ? (
          <video
            key={result.segment_id} // a different moment is a different element, not a re-seek
            ref={video}
            className="viewer__video"
            src={result.clip_url}
            poster={result.thumbnail_url}
            controls
            autoPlay
            playsInline
            preload="metadata"
            onLoadedMetadata={clampToSegment}
            onTimeUpdate={stopAtEnd}
            onPlay={replayFromStart}
          />
        ) : (
          // No source video on this server: the frame that matched, not a dead player.
          <img className="viewer__video" src={result.thumbnail_url} alt="" />
        )}
      </div>

      <div className="viewer__side">
        <p className="viewer__rank">
          Result {rank} of {total}
        </p>
        <h3 className="viewer__title" title={title}>
          {title}
        </h3>

        <dl className="viewer__facts">
          <div>
            <dt>Moment</dt>
            <dd>
              {range(result.start, result.end)}{" "}
              <span className="viewer__dim">({(result.end - result.start).toFixed(1)} s)</span>
            </dd>
          </div>
          <div>
            <dt>Score</dt>
            <dd title="Cosine similarity between the query and this segment">
              {result.score.toFixed(3)}
            </dd>
          </div>
          {result.matched_frame_time !== null ? (
            <div>
              <dt>Best frame</dt>
              <dd>{timecode(result.matched_frame_time)}</dd>
            </div>
          ) : null}
          <div>
            <dt>Video</dt>
            <dd>
              <code>{result.video_id}</code>
            </dd>
          </div>
        </dl>

        {/* The source file, from the start: the fragment is dropped on purpose. */}
        {result.clip_url ? (
          <a
            className="button viewer__open"
            href={result.clip_url.split("#")[0]}
            target="_blank"
            rel="noreferrer"
          >
            See the whole video ↗
          </a>
        ) : (
          <p className="viewer__dim">The source video is not available on this server.</p>
        )}

        <div className="viewer__nav">
          <button type="button" className="button" onClick={() => onStep(-1)} disabled={rank === 1}>
            ← Previous
          </button>
          <button
            type="button"
            className="button"
            onClick={() => onStep(1)}
            disabled={rank === total}
          >
            Next →
          </button>
        </div>
      </div>

      <button type="button" className="viewer__close" onClick={onClose} aria-label="Close">
        <CloseIcon />
      </button>
    </div>
  );
}
