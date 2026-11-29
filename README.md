# Q-FEP project site (`gh-pages`)

Static site for https://mdcubed.github.io/Q/ — no build step. This orphan branch shares no history with the code branches and is never part of an upstream PR.

| Path | Page |
| --- | --- |
| `index.html` | Showcase (keeps a fallback copy of the campaign numbers in `#campaign-fallback`; update it if you change the countdown payload) |
| `physics.html` | Physics and numerical architecture (KaTeX from jsDelivr) |
| `beta/index.html` | Self-contained Beta countdown |
| `assets/` | Shared CSS/JS, logos (background rects removed), screenshots |

## Update the countdown without editing HTML

Drop a `beta/status.json` next to the page. Top-level keys replace the embedded payload; nested objects (`eta`, `snapshot_counts`) are merged key by key. Example:

```json
{ "snapshot_iso": "2026-12-01T09:00:00+01:00",
  "snapshot_counts": { "completed": 512, "running": 48, "pending": 594 } }
```

Keep it public-safe: only the public names already used on the page.

## Preview locally

```bash
python3 -m http.server 8077 --bind 127.0.0.1   # then open http://127.0.0.1:8077/
```

## Publish

Repo Settings → Pages → Source: *Deploy from a branch* → `gh-pages` / `/ (root)`.
