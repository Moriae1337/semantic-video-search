import type { SearchResult } from "../api";
import { range } from "../format";
import { PlayIcon } from "./Icons";

interface Props {
  result: SearchResult;
  rank: number;
  /** Score of the best hit, so the bar compares hits with each other, not with 1.0. */
  best: number;
  selected: boolean;
  onOpen: () => void;
}

/** One moment in the grid. Clicking it opens the big player below the row (see `ResultGrid`). */
export function ResultCard({ result, rank, best, selected, onOpen }: Props) {
  const title = result.video_title ?? result.video_id;
  const share = best > 0 ? Math.max(0.08, result.score / best) : 0;

  return (
    <article className={`card${selected ? " card--selected" : ""}`}>
      <button
        type="button"
        className="card__frame card__play"
        onClick={onOpen}
        aria-expanded={selected}
        aria-label={`Play ${title} from ${range(result.start, result.end)}`}
      >
        <img
          className="card__media"
          src={result.thumbnail_url}
          alt=""
          loading="lazy"
          decoding="async"
        />
        <span className="card__playIcon">
          <PlayIcon size={26} />
        </span>
        <span className="card__rank">{rank}</span>
        <span className="card__time">{range(result.start, result.end)}</span>
      </button>

      <div className="card__meta">
        <span className="card__title" title={title}>
          {title}
        </span>
        <span
          className="card__score"
          title={`Cosine similarity ${result.score.toFixed(4)}. The bar compares this hit with the best one.`}
        >
          {result.score.toFixed(3)}
        </span>
      </div>
      <div className="card__bar" aria-hidden="true">
        <i style={{ transform: `scaleX(${share})` }} />
      </div>
    </article>
  );
}
