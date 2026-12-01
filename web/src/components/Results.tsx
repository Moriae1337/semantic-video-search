import type { SearchState } from "../state";
import { AlertIcon } from "./Icons";
import { ResultGrid } from "./ResultGrid";

interface Props {
  state: SearchState;
  /** Points in the index, from /health: tells "nothing matched" apart from "nothing indexed". */
  points: number | null;
  onRetry: () => void;
}

export function Results({ state, points, onRetry }: Props) {
  if (state.kind === "idle") {
    return (
      <Empty
        title="Describe a moment."
        hint="Search looks inside the videos, not at their titles: write what should be visible on screen."
      />
    );
  }

  if (state.kind === "loading") {
    return (
      <>
        <p className="meta" aria-live="polite">
          Searching for “{state.query}”…
        </p>
        <div className="grid">
          {Array.from({ length: 8 }, (_, index) => (
            <div className="card card--skeleton" key={index} aria-hidden="true">
              <div className="card__frame" />
              <div className="card__meta">
                <span className="skeleton skeleton--title" />
                <span className="skeleton skeleton--score" />
              </div>
            </div>
          ))}
        </div>
      </>
    );
  }

  if (state.kind === "error") {
    return (
      <div className="state state--error" role="alert">
        <span className="state__icon">
          <AlertIcon size={22} />
        </span>
        <h2 className="state__title">
          {state.offline ? "The API is not answering" : "Search failed"}
        </h2>
        <p className="state__hint">
          {state.offline ? (
            <>
              Nothing is listening on this address. Start the backend with{" "}
              <code>uvicorn svs.api:app --port 8000</code> and try again.
            </>
          ) : (
            state.message
          )}
        </p>
        <button type="button" className="button" onClick={onRetry}>
          Try again
        </button>
      </div>
    );
  }

  const { response } = state;
  if (response.results.length === 0) {
    return (
      <Empty
        title={`Nothing matched “${response.query}”.`}
        hint={
          points === 0
            ? "The index is empty — upload a video below, or run `python -m svs.index` over the dataset."
            : "Try fewer words, or describe what is visible instead of naming it."
        }
      />
    );
  }

  return (
    <>
      <p className="meta" aria-live="polite">
        <strong>{response.results.length}</strong> moments · {Math.round(response.took_ms)} ms ·{" "}
        <code>{response.model}</code>
      </p>
      <ResultGrid response={response} />
    </>
  );
}

function Empty({ title, hint }: { title: string; hint: string }) {
  return (
    <div className="state">
      <h2 className="state__title">{title}</h2>
      <p className="state__hint">{hint}</p>
    </div>
  );
}
