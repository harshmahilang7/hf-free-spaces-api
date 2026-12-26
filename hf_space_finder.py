"""
HF Free ZeroGPU Space Finder & Local JSON API (Zero AI)
-------------------------------------------------------
Pure-Python scanner (uses no AI) that scans Hugging Face's public
/api/spaces endpoint across trending, most-liked, and category feeds
to find currently RUNNING public ZeroGPU Gradio Spaces for Image,
Video, Audio, and Text generation, ranks the best models at the top,
saves discovered_spaces.json, and can serve them as a local REST API.

Usage:
    python hf_space_finder.py             # Scan & save discovered_spaces.json
    python hf_space_finder.py --serve     # Scan & start local API on :8080
"""

from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

HF_SPACES_API = "https://huggingface.co/api/spaces"

CATEGORY_QUERIES: dict[str, list[str]] = {
    "image": ["flux", "sdxl", "image generation", "text-to-image", "diffusion"],
    "video": ["wan2", "ltx-video", "image-to-video", "text-to-video", "hunyuanvideo"],
    "audio": ["stable-audio", "musicgen", "text-to-audio", "tts", "audio generation"],
    "text": ["qwen", "llama", "deepseek", "mistral", "chat"],
}

TOP_MODEL_KEYWORDS: dict[str, tuple[str, ...]] = {
    "image": ("flux.2", "flux.1-dev", "flux.1-schnell", "sdxl-lightning", "flux", "sdxl"),
    "video": ("wan2.2", "wan2.1", "ltx-video", "hunyuan", "cogvideo", "video"),
    "audio": ("stable-audio", "musicgen", "kokoro", "audioldm", "audio"),
    "text": ("deepseek", "qwen", "llama", "gemma", "mistral", "chat"),
}

GLOBAL_SORTS: tuple[str, ...] = ("trendingScore", "likes")


@dataclass
class SpaceInfo:
    id: str
    url: str
    category: str
    likes: int
    trending_score: float
    hardware: str
    sdk: str
    rank_score: float


def fetch_spaces(
    query: str | None = None,
    sort: str = "likes",
    limit: int = 50,
) -> list[dict[str, Any]]:
    query_params: dict[str, Any] = {
        "sort": sort,
        "direction": "-1",
        "limit": limit,
        "full": "true",
    }
    if query:
        query_params["search"] = query
    params = urllib.parse.urlencode(query_params)
    req = urllib.request.Request(
        f"{HF_SPACES_API}?{params}",
        headers={"User-Agent": "hf-space-finder/1.0"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def infer_category(space_id: str, card_data: dict[str, Any] | None) -> str | None:
    text = space_id.lower()
    if card_data:
        title = str(card_data.get("title") or "").lower()
        tags = " ".join(str(t).lower() for t in (card_data.get("tags") or []))
        text = f"{text} {title} {tags}"

    for cat in ("video", "audio", "image", "text"):
        if any(kw in text for kw in TOP_MODEL_KEYWORDS[cat]):
            return cat
    return None


def score_space(space_id: str, likes: int, trending: float, category: str) -> float:
    lower_id = space_id.lower()
    keyword_bonus = 0.0
    keywords = TOP_MODEL_KEYWORDS.get(category, ())
    for idx, kw in enumerate(keywords):
        if kw in lower_id:
            keyword_bonus += (len(keywords) - idx) * 250.0
            break
    return float(likes) + (float(trending) * 10.0) + keyword_bonus


def _collect_running_zerogpu(
    items: list[dict[str, Any]],
    forced_category: str | None,
    buckets: dict[str, dict[str, SpaceInfo]],
) -> None:
    for item in items:
        space_id = item.get("id", "")
        if not space_id or item.get("private", False) or item.get("disabled", False):
            continue

        runtime = item.get("runtime") or {}
        if runtime.get("stage") != "RUNNING":
            continue

        hw = str((runtime.get("hardware") or {}).get("current") or "")
        if "zero" not in hw.lower():
            continue

        sdk = str(item.get("sdk") or "")
        if sdk and sdk.lower() != "gradio":
            continue

        category = forced_category or infer_category(space_id, item.get("cardData"))
        if not category:
            continue

        likes = int(item.get("likes") or 0)
        trending = float(item.get("trendingScore") or 0.0)
        rank_score = score_space(space_id, likes, trending, category)

        bucket = buckets[category]
        if space_id not in bucket or rank_score > bucket[space_id].rank_score:
            bucket[space_id] = SpaceInfo(
                id=space_id,
                url=f"https://huggingface.co/spaces/{space_id}",
                category=category,
                likes=likes,
                trending_score=trending,
                hardware=hw,
                sdk=sdk or "gradio",
                rank_score=round(rank_score, 2),
            )


def build_daily_catalog(
    output_path: Path | None = None,
    top_n: int = 15,
) -> dict[str, Any]:
    buckets: dict[str, dict[str, SpaceInfo]] = {cat: {} for cat in CATEGORY_QUERIES}

    for sort_key in GLOBAL_SORTS:
        try:
            _collect_running_zerogpu(fetch_spaces(sort=sort_key, limit=100), None, buckets)
        except Exception as exc:
            print(f"[warn] global sweep '{sort_key}' failed: {exc}")

    for category, queries in CATEGORY_QUERIES.items():
        for query in queries:
            try:
                _collect_running_zerogpu(fetch_spaces(query=query, limit=30), category, buckets)
            except Exception as exc:
                print(f"[warn] query '{query}' failed: {exc}")

    catalog: dict[str, Any] = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "categories": {},
    }
    for category, bucket in buckets.items():
        ranked = sorted(bucket.values(), key=lambda s: s.rank_score, reverse=True)[:top_n]
        catalog["categories"][category] = [asdict(s) for s in ranked]

    if output_path is not None:
        output_path.write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    return catalog


def run_with_fallback(
    catalog: dict[str, Any],
    category: str,
    prompt: str,
    hf_token: str | None = None,
) -> Any:
    """Try top-ranked Spaces in order until one succeeds (public pool if hf_token is None)."""
    from gradio_client import Client

    candidates = catalog.get("categories", {}).get(category, [])
    if not candidates:
        raise RuntimeError(f"No running ZeroGPU Spaces found for category '{category}'")

    last_err: Exception | None = None
    for entry in candidates:
        space_id = entry["id"]
        try:
            print(f"[try] {space_id} (likes={entry['likes']}, hw={entry['hardware']})")
            client = Client(space_id, hf_token=hf_token)
            return client.predict(prompt)
        except Exception as exc:
            print(f"[skip] {space_id} failed: {exc}")
            last_err = exc
    raise RuntimeError(f"All Spaces failed for '{category}': {last_err}")


def serve_api(out_file: Path, host: str = "127.0.0.1", port: int = 8080) -> None:
    state = {"catalog": build_daily_catalog(out_file)}

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: Any) -> None:
            body = json.dumps(payload, indent=2).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if parsed.path == "/refresh":
                state["catalog"] = build_daily_catalog(out_file)
                self._send_json(200, state["catalog"])
                return
            if parsed.path == "/best":
                cat = (qs.get("category") or [None])[0]
                if cat:
                    items = state["catalog"]["categories"].get(cat)
                    if items is None:
                        self._send_json(404, {"error": f"Unknown category: {cat}"})
                    else:
                        self._send_json(
                            200,
                            {
                                "category": cat,
                                "default": items[0] if items else None,
                                "fallbacks": items[1:],
                            },
                        )
                else:
                    best = {
                        c: {
                            "default": items[0] if items else None,
                            "fallbacks": items[1:],
                        }
                        for c, items in state["catalog"]["categories"].items()
                    }
                    self._send_json(200, best)
                return
            if parsed.path == "/spaces":
                cat = (qs.get("category") or [None])[0]
                if cat:
                    items = state["catalog"]["categories"].get(cat)
                    if items is None:
                        self._send_json(404, {"error": f"Unknown category: {cat}"})
                    else:
                        self._send_json(200, {"category": cat, "spaces": items})
                else:
                    self._send_json(200, state["catalog"])
                return
            self._send_json(
                200,
                {
                    "endpoints": [
                        "GET /best",
                        "GET /best?category=image|video|audio|text",
                        "GET /spaces",
                        "GET /spaces?category=image|video|audio|text",
                        "GET /refresh",
                    ]
                },
            )

    print(f"Serving HF Free Spaces API at http://{host}:{port}")
    ThreadingHTTPServer((host, port), Handler).serve_forever()


def print_summary(catalog: dict[str, Any]) -> None:
    print(f"\n=== Discovered Running ZeroGPU Spaces ({catalog['updated_at_utc']}) ===")
    for category, spaces in catalog["categories"].items():
        print(f"\n[{category.upper()}] ({len(spaces)} found)")
        for idx, s in enumerate(spaces[:5], start=1):
            print(f"  {idx}. {s['id']} | likes={s['likes']} | hw={s['hardware']} | {s['url']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HF Free ZeroGPU Space Finder (No AI)")
    parser.add_argument("--serve", action="store_true", help="Start local REST API on port 8080")
    parser.add_argument("--port", type=int, default=8080, help="Port for --serve")
    args = parser.parse_args()

    out_file = Path(__file__).with_name("discovered_spaces.json")
    if args.serve:
        serve_api(out_file, port=args.port)
    else:
        data = build_daily_catalog(out_file)
        print_summary(data)
        print(f"\nSaved catalog to: {out_file}")
