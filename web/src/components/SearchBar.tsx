import { type FormEvent, useRef } from "react";

import { ChevronIcon, CloseIcon, SearchIcon } from "./Icons";

const EXAMPLES = [
  "a dog running on the beach",
  "a man cooking in a kitchen",
  "people dancing at a party",
  "a car driving on a highway",
  "a basketball game",
];

/** How many moments to ask for. Four steps are enough; it sits inside the field, out of the way. */
const K_OPTIONS = [6, 12, 24, 48] as const;

interface Props {
  query: string;
  onQueryChange: (value: string) => void;
  k: number;
  onKChange: (value: number) => void;
  /** Called with an explicit query when a chip is clicked (state has not updated yet). */
  onSubmit: (query?: string) => void;
  /** Empties the field and takes the results away with it. */
  onClear: () => void;
  busy: boolean;
}

export function SearchBar({ query, onQueryChange, k, onKChange, onSubmit, onClear, busy }: Props) {
  const input = useRef<HTMLInputElement>(null);

  function submit(event: FormEvent) {
    event.preventDefault();
    onSubmit();
  }

  function clear() {
    onClear();
    input.current?.focus(); // ready for the next query, no extra click
  }

  return (
    <section className="search">
      <form className="search__form" onSubmit={submit} role="search">
        <div className={`field${query ? " field--clearable" : ""}`}>
          <span className="field__icon">
            <SearchIcon />
          </span>
          <input
            ref={input}
            className="field__input"
            type="text"
            value={query}
            onChange={(event) => onQueryChange(event.target.value)}
            placeholder="a dog running on the beach"
            aria-label="Describe the moment you are looking for"
            autoFocus
            maxLength={500}
          />
          <span className="field__tools">
            {query ? (
              <button
                type="button"
                className="field__clear"
                onClick={clear}
                aria-label="Clear the search"
                title="Clear the search"
              >
                <CloseIcon size={15} />
              </button>
            ) : null}
            <span className="field__k">
              <select
                className="field__select"
                value={k}
                onChange={(event) => onKChange(Number(event.target.value))}
                aria-label="How many results to show"
              >
                {K_OPTIONS.map((option) => (
                  <option key={option} value={option}>
                    {option} results
                  </option>
                ))}
              </select>
              <ChevronIcon size={14} />
            </span>
          </span>
        </div>
        <button className="button button--primary" type="submit" disabled={busy}>
          {busy ? "Searching…" : "Search"}
        </button>
      </form>

      <ul className="chips" aria-label="Example queries">
        {EXAMPLES.map((example) => (
          <li key={example}>
            <button
              type="button"
              className="chip"
              onClick={() => {
                onQueryChange(example);
                onSubmit(example);
              }}
            >
              {example}
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}
