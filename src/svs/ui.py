"""D3: Gradio search page. Mounted into the FastAPI app at /ui (see svs.api).

It calls the same `SearchService` as POST /search in-process, so there is no second model in
memory and no HTTP hop. Videos play straight from /media with a "#t=start,end" fragment.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from html import escape

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no telemetry calls

import gradio as gr  # noqa: E402

from svs.schemas import SearchRequest, SearchResponse  # noqa: E402

EXAMPLES = [
    "a man cooking in a kitchen",
    "a dog playing in the snow",
    "people dancing at a party",
    "a car driving on a highway",
    "a woman putting on makeup",
    "a basketball game",
]

CSS = """
.svs-grid { display: grid; gap: 14px;
            grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); }
.svs-card { border: 1px solid var(--border-color-primary); border-radius: 10px; overflow: hidden;
            background: var(--block-background-fill); }
.svs-card video, .svs-card img { width: 100%; object-fit: cover; aspect-ratio: 4 / 3;
                                 background: #000; display: block; }
.svs-meta { padding: 8px 10px; font-size: 13px; display: flex; justify-content: space-between;
            gap: 8px; }
.svs-title { font-weight: 600; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.svs-score { font-variant-numeric: tabular-nums; opacity: .75; white-space: nowrap; }
"""


def fmt_time(t: float) -> str:
    m, s = divmod(t, 60)
    return f"{int(m)}:{s:04.1f}"


def render(resp: SearchResponse) -> str:
    """Result cards. Each is a <video> that starts at the segment and stops at its end."""
    if not resp.results:
        return "<p>No results. Is the index empty?</p>"
    cards = []
    for rank, r in enumerate(resp.results, 1):
        title = escape(r.video_title or r.video_id)
        if r.clip_url:
            media = (
                f'<video controls preload="none" poster="{escape(r.thumbnail_url)}" '
                f'src="{escape(r.clip_url)}"></video>'
            )
        else:  # deployed demo: no source videos, show the thumbnail only
            media = f'<img src="{escape(r.thumbnail_url)}" alt="" loading="lazy">'
        cards.append(
            f'<div class="svs-card">{media}'
            f'<div class="svs-meta"><span class="svs-title">{rank}. {title} · '
            f"{fmt_time(r.start)}–{fmt_time(r.end)}</span>"
            f'<span class="svs-score">{r.score:.3f}</span></div></div>'
        )
    return f'<div class="svs-grid">{"".join(cards)}</div>'


def build_ui(get_service: Callable) -> gr.Blocks:
    """`get_service()` returns the app's SearchService (it exists only after startup)."""

    def run(query: str, k: int) -> tuple[str, str]:
        query = (query or "").strip()
        if not query:
            return "", "Type what you are looking for."
        try:
            resp = get_service().search(SearchRequest(query=query[:500], k=int(k)))
        except Exception as e:  # show the problem on the page instead of a red Gradio error
            return "", f"Search failed: {type(e).__name__}: {e}"
        status = f"{len(resp.results)} moments · {resp.took_ms:.0f} ms · `{resp.model}`"
        return render(resp), status

    with gr.Blocks(title="Semantic Video Search") as ui:
        gr.HTML(f"<style>{CSS}</style>")
        gr.Markdown(
            "# Semantic Video Search\nDescribe a moment; get the 5-second clips that match."
        )
        with gr.Row():
            query = gr.Textbox(
                placeholder="a dog running on the beach", show_label=False, scale=5, autofocus=True
            )
            k = gr.Slider(1, 48, value=12, step=1, label="Results", scale=1)
            button = gr.Button("Search", variant="primary", scale=1)
        gr.Examples(EXAMPLES, inputs=query)
        status = gr.Markdown()
        results = gr.HTML()

        query.submit(run, [query, k], [results, status])
        button.click(run, [query, k], [results, status])
    return ui
