# Semantic Video Search

[![CI](https://github.com/Moriae1337/semantic-video-search/actions/workflows/ci.yml/badge.svg)](https://github.com/Moriae1337/semantic-video-search/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**Find the moment in a video by describing what's in it.** Type "a man cooking in a kitchen" and
get the 5-second moments that show it, with timestamps, across 10,000 videos (41 hours).
No titles or tags needed: the search looks at the frames.

<!-- TODO: live demo link -->

![Search results for "a man cooking in a kitchen"](docs/screenshots/demo-results.jpg)

![The player opens the video right at the found moment](docs/screenshots/demo-player.jpg)

## How it works

```mermaid
flowchart LR
    V[Videos] -->|5 s segments,<br/>4 frames each| E[CLIP vectors]
    E --> Q[(Qdrant)]
    T[Text query] -->|CLIP| Q
    Q --> R[Moments with<br/>timestamps]
```

Videos are cut into 5-second segments, and [CLIP](https://github.com/mlfoundations/open_clip)
turns their frames into vectors. A text query goes into the same vector space, and
[Qdrant](https://qdrant.tech) returns the closest segments. Indexing runs on Apache Spark:
10,000 videos take 11 minutes on one machine.

On MSR-VTT, the right video is ranked first for **23.5 %** of queries, with no fine-tuning
(the published CLIP zero-shot result is 21.4 %).

## Quick start

```bash
uv venv -p 3.12
uv pip install -e ".[all]"

python -m svs.ingest data/sample          # cut videos into segments
python -m svs.index                       # frames -> CLIP -> Qdrant
python -m svs.search "a dog on a beach"   # search from the terminal
```

Set `SVS_QDRANT_PATH=data/qdrant` to keep the index in a local folder, or `SVS_QDRANT_URL` and
`SVS_QDRANT_API_KEY` in `.env` for Qdrant Cloud.

### Web app

```bash
cd web && npm install && npm run build && cd ..
uvicorn svs.api:app --port 8000
```

Open http://localhost:8000. The API docs are at `/docs`.

```bash
curl -X POST http://localhost:8000/search -H "Content-Type: application/json" \
  -d '{"query": "a man cooking in a kitchen", "k": 3}'
```

### AI agents (MCP)

An agent can search the library for you: it writes the query, looks at the thumbnails and picks
the moments that fit.

![A chat where the agent calls the search](docs/screenshots/mcp-agent.jpg)

```bash
claude mcp add svs -- <repo>/.venv/Scripts/python.exe -m svs.mcp_server --project-dir <repo>
```

## License

[MIT](LICENSE)
