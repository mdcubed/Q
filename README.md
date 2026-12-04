# Q-FEP project site (`gh-pages`)

Static site for https://mdcubed.github.io/Q/ — no build step. This orphan branch shares no history with the code branches and is never part of an upstream PR.

| Path | Page |
| --- | --- |
| `index.html` | Showcase and release summary |
| `physics.html` | Physics and numerical architecture (KaTeX from jsDelivr) |
| `beta/index.html` | Beta status, open-source links, upgrade summary, and validation milestones |
| `assets/` | Shared CSS/JS, logos (background rects removed), screenshots |

## Update status without editing HTML

Drop a `beta/status.json` next to the page. Top-level keys replace the embedded payload; nested objects (`summary_metrics`) are merged key by key. Example:

```json
{ "snapshot_iso": "2026-12-05T00:35:00+01:00",
  "release_status": "postponed",
  "summary_metrics": { "commits_ahead": 210, "commits_behind": 0 } }
```

Keep it public-safe: only the public names already used on the page.

## Preview locally

```bash
python3 -m http.server 8077 --bind 127.0.0.1   # then open http://127.0.0.1:8077/
```

## Publish

Repo Settings → Pages → Source: *Deploy from a branch* → `gh-pages` / `/ (root)`.
