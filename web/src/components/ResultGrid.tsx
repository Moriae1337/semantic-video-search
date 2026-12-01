import {
  type CSSProperties,
  Fragment,
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
} from "react";

import type { SearchResponse } from "../api";
import { ResultCard } from "./ResultCard";
import { Viewer } from "./Viewer";

const GAP = 18; // keep in sync with .grid { gap } — the caret is positioned with it

interface Props {
  response: SearchResponse;
}

/**
 * The results grid, with one result expanded in place.
 *
 * Like image search: clicking a thumbnail opens a full-width panel directly under *its row*, so
 * the grid keeps its shape and the neighbours stay visible. That needs the real column count,
 * which only the browser knows (the grid is `auto-fill`), so it is measured and re-measured.
 */
export function ResultGrid({ response }: Props) {
  const grid = useRef<HTMLDivElement>(null);
  const [columns, setColumns] = useState(1);
  const [selected, setSelected] = useState<number | null>(null);

  useLayoutEffect(() => {
    const element = grid.current;
    if (!element) return;
    const measure = () => {
      const tracks = getComputedStyle(element).gridTemplateColumns.split(" ").filter(Boolean);
      setColumns(Math.max(1, tracks.length));
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  // A new search starts closed.
  useEffect(() => setSelected(null), [response]);

  const step = useCallback(
    (delta: number) => {
      setSelected((current) => {
        if (current === null) return current;
        const next = current + delta;
        return next >= 0 && next < response.results.length ? next : current;
      });
    },
    [response.results.length],
  );

  const close = useCallback(() => setSelected(null), []);

  // The panel goes after the last card of the selected card's row.
  const lastInRow =
    selected === null
      ? -1
      : Math.min(Math.floor(selected / columns) * columns + columns - 1, response.results.length - 1);
  const best = response.results[0]?.score ?? 0;
  const open = selected === null ? null : response.results[selected];

  return (
    <div className="grid" ref={grid}>
      {response.results.map((result, index) => (
        <Fragment key={result.segment_id}>
          <ResultCard
            result={result}
            rank={index + 1}
            best={best}
            selected={index === selected}
            onOpen={() => setSelected(index)}
          />
          {open && index === lastInRow ? (
            <Viewer
              result={open}
              rank={(selected ?? 0) + 1}
              total={response.results.length}
              onClose={close}
              onStep={step}
              style={caretPosition(selected ?? 0, columns)}
            />
          ) : null}
        </Fragment>
      ))}
    </div>
  );
}

/**
 * Where the little arrow on top of the panel points: the centre of the selected column.
 * Done in CSS so it follows the grid as it is resized, with no second measurement here.
 */
function caretPosition(selected: number, columns: number) {
  return {
    "--caret-column": String(selected % columns),
    "--caret-columns": String(columns),
    "--caret-gap": `${GAP}px`,
  } as CSSProperties;
}
