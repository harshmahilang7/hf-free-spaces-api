"""
HF Free ZeroGPU Space Finder & Multi-Provider Auto-Switching API (Zero AI)
--------------------------------------------------------------------------
Pure-Python scanner (uses no AI) that scans Hugging Face's public
/api/spaces endpoint across trending, most-liked, and category feeds
to find currently RUNNING public ZeroGPU Gradio Spaces for Image,
Video, Audio, and Text generation, ranks the highest-detail models at
the top, exports discovered_spaces.json + SPACES.txt, supports continuous
background scanning (--watch), and provides a local REST API with
automatic watermark-free fallback across:
  1. Cloudflare Workers AI (optional CF_ACCOUNT_ID + CF_API_TOKEN env vars)
  2. Hugging Face ZeroGPU Spaces (top-ranked, with cooldown rotation)
  3. AI Horde (high-detail SDXL/Flux models, watermark-free, no daily cap)

Usage:
    python hf_space_finder.py                     # Scan once & save JSON + SPACES.txt
    python hf_space_finder.py --serve             # Scan & start local API on :8080
    python hf_space_finder.py --serve --watch 60  # Re-scan every 60s in background
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

HF_SPACES_API = "https://huggingface.co/api/spaces"
AI_HORDE_API = "https://aihorde.net/api/v2"

CATEGORY_QUERIES: dict[str, list[str]] = {
    "image": ["flux", "sdxl", "image generation", "text-to-image", "diffusion"],
    "video": ["wan2", "ltx-video", "image-to-video", "text-to-video", "hunyuanvideo"],
    "audio": ["stable-audio", "musicgen", "text-to-audio", "tts", "audio generation"],
    "text": ["qwen", "llama", "deepseek", "mistral", "chat"],
}

TOP_MODEL_KEYWORDS: dict[str, tuple[str, ...]] = {
    "image": ("flux.2", "flux.1-dev", "flux-dev", "sd3.5", "flux.1-schnell", "sdxl-lightning", "flux", "sdxl"),
    "video": ("wan2.2-14b", "wan2.2", "wan2.1", "hunyuanvideo", "ltx-video", "cogvideo", "video"),
    "audio": ("stable-audio-open", "stable-audio", "musicgen-large", "musicgen", "kokoro", "audioldm", "audio"),
    "text": ("deepseek-r1", "deepseek", "qwen2.5-72b", "qwen3", "llama-3.3", "llama", "gemma", "mistral", "chat"),
}

GLOBAL_SORTS: tuple[str, ...] = ("trendingScore", "likes")

NEGATIVE_QUALITY_PROMPT = (
    "blurry, out of focus, low quality, lowres, watermark, text, logo, signature, "
    "distorted face, bad eyes, extra fingers, deformed"
)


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
    query_params: list[tuple[str, Any]] = [
        ("sort", sort),
        ("direction", "-1"),
        ("limit", limit),
        ("expand[]", "runtime"),
        ("expand[]", "sdk"),
        ("expand[]", "likes"),
        ("expand[]", "trendingScore"),
        ("expand[]", "cardData"),
    ]
    if query:
        query_params.append(("search", query))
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
        if cat == "text" and ("image" in text or "tts" in text or "3d" in text):
            continue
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


def write_text_catalog(catalog: dict[str, Any], text_path: Path) -> None:
    lines = [
        f"HF Free ZeroGPU Spaces Catalog (Updated: {catalog['updated_at_utc']})",
        "=" * 72,
    ]
    for category, spaces in catalog["categories"].items():
        lines.append(f"\n[{category.upper()}] ({len(spaces)} running)")
        for idx, s in enumerate(spaces, start=1):
            tag = " [DEFAULT #1]" if idx == 1 else ""
            lines.append(
                f"  {idx}. {s['url']} | id={s['id']} | likes={s['likes']} | hw={s['hardware']}{tag}"
            )
    text_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_daily_catalog(
    output_path: Path | None = None,
    text_path: Path | None = None,
    top_n: int | None = None,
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
        ranked = sorted(bucket.values(), key=lambda s: s.rank_score, reverse=True)
        if top_n is not None:
            ranked = ranked[:top_n]
        catalog["categories"][category] = [asdict(s) for s in ranked]

    if output_path is not None:
        output_path.write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    if text_path is not None:
        write_text_catalog(catalog, text_path)
    return catalog


def generate_via_cloudflare(
    prompt: str,
    account_id: str | None = None,
    api_token: str | None = None,
    model: str = "@cf/black-forest-labs/flux-1-schnell",
) -> dict[str, Any]:
    """Watermark-free, sharp 1024px FLUX image via Cloudflare Workers AI (10k free Neurons/day)."""
    cf_account = account_id or os.environ.get("CF_ACCOUNT_ID", "")
    cf_token = api_token or os.environ.get("CF_API_TOKEN", "")
    if not cf_account or not cf_token:
        raise RuntimeError("CF_ACCOUNT_ID and CF_API_TOKEN not configured")

    url = f"https://api.cloudflare.com/client/v4/accounts/{cf_account}/ai/run/{model}"
    req = urllib.request.Request(
        url,
        data=json.dumps({"prompt": prompt, "steps": 6}).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {cf_token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = resp.read()
        content_type = resp.headers.get("Content-Type", "")

    if "application/json" in content_type:
        data = json.loads(raw.decode("utf-8"))
        img_b64 = data["result"]["image"]
    else:
        img_b64 = base64.b64encode(raw).decode("ascii")

    return {
        "provider": "cloudflare_workers_ai",
        "space_id": model,
        "category": "image",
        "watermark_free": True,
        "output_base64": img_b64,
    }


def generate_via_ai_horde(
    prompt: str,
    api_key: str = "0000000000",
    timeout_s: int = 120,
) -> dict[str, Any]:
    """Watermark-free, sharp high-detail SDXL/Flux fallback via AI Horde (no daily cap)."""
    full_prompt = f"{prompt}, ultra detailed, sharp focus, 8k ### {NEGATIVE_QUALITY_PROMPT}"
    req = urllib.request.Request(
        f"{AI_HORDE_API}/generate/async",
        data=json.dumps(
            {
                "prompt": full_prompt,
                "models": [
                    "AlbedoBase XL (SDXL)",
                    "Juggernaut XL",
                    "ICBINP XL",
                    "Flux.1-Schnell fp8 (Compact)",
                ],
                "params": {
                    "width": 1024,
                    "height": 1024,
                    "steps": 30,
                    "cfg_scale": 7.0,
                    "sampler_name": "k_dpmpp_2m",
                    "karras": True,
                },
            }
        ).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "apikey": api_key,
            "Client-Agent": "hf-free-spaces-api:1.0:github",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        job_id = json.loads(resp.read().decode("utf-8"))["id"]

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        with urllib.request.urlopen(f"{AI_HORDE_API}/generate/check/{job_id}", timeout=15) as resp:
            status = json.loads(resp.read().decode("utf-8"))
        if status.get("done"):
            break
        time.sleep(3)

    with urllib.request.urlopen(f"{AI_HORDE_API}/generate/status/{job_id}", timeout=20) as resp:
        result = json.loads(resp.read().decode("utf-8"))
    generations = result.get("generations") or []
    if not generations:
        raise RuntimeError("AI Horde returned no generations before timeout")
    img_url_or_b64 = generations[0]["img"]
    return {
        "provider": "ai_horde",
        "space_id": generations[0].get("model", "aihorde.net"),
        "category": "image",
        "watermark_free": True,
        "output": img_url_or_b64 if img_url_or_b64.startswith("http") else base64.b64encode(base64.b64decode(img_url_or_b64)).decode("ascii"),
    }


class AutoSwitchRunner:
    """Calls watermark-free providers & top-ranked Spaces with cooldown switching."""

    def __init__(self, catalog: dict[str, Any], cooldown_seconds: int = 90) -> None:
        self.catalog = catalog
        self.cooldown_seconds = cooldown_seconds
        self._cooldown_until: dict[str, float] = {}

    def _ordered_candidates(self, category: str) -> list[dict[str, Any]]:
        now = time.time()
        all_items = self.catalog.get("categories", {}).get(category, [])
        ready = [s for s in all_items if self._cooldown_until.get(s["id"], 0.0) <= now]
        cooling = [s for s in all_items if self._cooldown_until.get(s["id"], 0.0) > now]
        return ready + cooling

    @staticmethod
    def _smart_predict(client: Any, prompt: str) -> Any:
        api_info = client.view_api(return_format="dict")
        named = api_info.get("named_endpoints") or {}
        for endpoint in ("/infer", "/generate", "/predict", "/run", *named.keys()):
            if endpoint not in named:
                continue
            params = named[endpoint].get("parameters") or []
            kwargs: dict[str, Any] = {}
            for p in params:
                pname = str(p.get("parameter_name") or "").lower()
                if "prompt" in pname or "text" in pname or "message" in pname:
                    kwargs[p["parameter_name"]] = prompt
                    break
            if kwargs:
                return client.predict(api_name=endpoint, **kwargs)
            if params:
                return client.predict(prompt, api_name=endpoint)
        return client.predict(prompt)

    def generate(
        self,
        category: str,
        prompt: str,
        hf_token: str | None = None,
        cf_account_id: str | None = None,
        cf_api_token: str | None = None,
    ) -> dict[str, Any]:
        last_err: Exception | None = None

        # 1. Cloudflare Workers AI first for images if credentials are configured (sharp, watermark-free)
        if category == "image" and (
            (cf_account_id and cf_api_token)
            or (os.environ.get("CF_ACCOUNT_ID") and os.environ.get("CF_API_TOKEN"))
        ):
            try:
                return generate_via_cloudflare(prompt, cf_account_id, cf_api_token)
            except Exception as exc:
                print(f"[switch] Cloudflare Workers AI failed ({exc})")
                last_err = exc

        # 2. Hugging Face ZeroGPU Spaces (top-ranked, watermark-free)
        try:
            from gradio_client import Client

            for entry in self._ordered_candidates(category):
                space_id = entry["id"]
                try:
                    print(f"[try] {space_id} (likes={entry['likes']}, hw={entry['hardware']})")
                    client_kwargs = {"token": hf_token} if hf_token else {}
                    client = Client(space_id, **client_kwargs)
                    output = self._smart_predict(client, prompt)
                    return {
                        "provider": "huggingface",
                        "space_id": space_id,
                        "category": category,
                        "watermark_free": True,
                        "output": output,
                    }
                except Exception as exc:
                    print(f"[switch] {space_id} failed ({exc}); cooling down {self.cooldown_seconds}s")
                    self._cooldown_until[space_id] = time.time() + self.cooldown_seconds
                    last_err = exc
        except ImportError as exc:
            last_err = exc

        # 3. AI Horde high-detail SDXL/Flux fallback for images (watermark-free, no daily cap)
        if category == "image":
            print("[fallback] Trying AI Horde (high-detail SDXL/Flux)...")
            return generate_via_ai_horde(prompt)

        raise RuntimeError(f"All providers failed for '{category}': {last_err}")


def run_with_fallback(
    catalog: dict[str, Any],
    category: str,
    prompt: str,
    hf_token: str | None = None,
) -> dict[str, Any]:
    return AutoSwitchRunner(catalog).generate(category, prompt, hf_token=hf_token)


def serve_api(
    out_file: Path,
    text_file: Path,
    host: str = "127.0.0.1",
    port: int = 8080,
    watch_seconds: int = 0,
) -> None:
    catalog = build_daily_catalog(out_file, text_file)
    state: dict[str, Any] = {
        "catalog": catalog,
        "runner": AutoSwitchRunner(catalog),
    }

    if watch_seconds > 0:
        def _watch_loop() -> None:
            while True:
                time.sleep(watch_seconds)
                try:
                    new_catalog = build_daily_catalog(out_file, text_file)
                    state["catalog"] = new_catalog
                    state["runner"].catalog = new_catalog
                    print(f"[watch] Refreshed catalog at {new_catalog['updated_at_utc']}")
                except Exception as exc:
                    print(f"[watch] Refresh failed: {exc}")

        threading.Thread(target=_watch_loop, daemon=True).start()
        print(f"[watch] Background scanner active every {watch_seconds}s")

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: Any) -> None:
            body = json.dumps(payload, indent=2, default=str).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if parsed.path == "/refresh":
                new_catalog = build_daily_catalog(out_file, text_file)
                state["catalog"] = new_catalog
                state["runner"].catalog = new_catalog
                self._send_json(200, new_catalog)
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
                        "POST /generate  {category, prompt}",
                    ]
                },
            )

        def do_POST(self) -> None:
            if urllib.parse.urlparse(self.path).path != "/generate":
                self._send_json(404, {"error": "Not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
                category = body.get("category", "image")
                prompt = body["prompt"]
                result = state["runner"].generate(
                    category,
                    prompt,
                    hf_token=body.get("hf_token"),
                    cf_account_id=body.get("cf_account_id"),
                    cf_api_token=body.get("cf_api_token"),
                )
                self._send_json(200, result)
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    print(f"Serving HF Free Spaces API at http://{host}:{port}")
    ThreadingHTTPServer((host, port), Handler).serve_forever()


def print_summary(catalog: dict[str, Any]) -> None:
    print(f"\n=== Discovered Running ZeroGPU Spaces ({catalog['updated_at_utc']}) ===")
    for category, spaces in catalog["categories"].items():
        print(f"\n[{category.upper()}] ({len(spaces)} found)")
        for idx, s in enumerate(spaces[:5], start=1):
            print(f"  {idx}. {s['id']} | likes={s['likes']} | hw={s['hardware']} | {s['url']}")


def run_benchmark(
    catalog: dict[str, Any],
    categories: tuple[str, ...] = ("image", "audio", "video", "text"),
    max_per_category: int = 2,
    hf_token: str | None = None,
) -> list[dict[str, Any]]:
    """Run a clean live benchmark on top HF Spaces per category and print a summary table."""
    from gradio_client import Client

    sample_prompts = {
        "image": "A modern minimalist desk lamp on a wooden table, studio lighting",
        "audio": "calm acoustic guitar melody, 10 seconds",
        "video": "waves gently crashing on a sandy beach at sunset",
        "text": "Say hello in one short sentence.",
    }
    results: list[dict[str, Any]] = []
    for cat in categories:
        candidates = catalog.get("categories", {}).get(cat, [])[:max_per_category]
        for entry in candidates:
            space_id = entry["id"]
            t0 = time.time()
            try:
                client_kwargs = {"token": hf_token} if hf_token else {}
                client = Client(space_id, **client_kwargs)
                output = AutoSwitchRunner._smart_predict(client, sample_prompts[cat])
                elapsed = round(time.time() - t0, 2)
                if isinstance(output, str) and Path(output).exists():
                    Path(output).unlink(missing_ok=True)
                results.append({"category": cat, "space_id": space_id, "status": "OK", "seconds": elapsed})
            except Exception as exc:
                elapsed = round(time.time() - t0, 2)
                err_msg = str(exc).splitlines()[0][:80]
                results.append({"category": cat, "space_id": space_id, "status": f"ERR: {err_msg}", "seconds": elapsed})

    print("\n=== Hugging Face Benchmark Summary ===")
    print(f"{'Category':<8} | {'Space':<42} | {'Time(s)':<7} | Status")
    print("-" * 90)
    for r in results:
        print(f"{r['category']:<8} | {r['space_id']:<42} | {r['seconds']:<7} | {r['status']}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HF Free ZeroGPU Space Finder (No AI)")
    parser.add_argument("--serve", action="store_true", help="Start local REST API on port 8080")
    parser.add_argument("--port", type=int, default=8080, help="Port for --serve")
    parser.add_argument("--watch", type=int, default=0, help="Auto-refresh interval in seconds (with --serve)")
    parser.add_argument("--benchmark", action="store_true", help="Run a live HF Spaces benchmark and print table")
    args = parser.parse_args()

    out_file = Path(__file__).with_name("discovered_spaces.json")
    text_file = Path(__file__).with_name("SPACES.txt")
    if args.serve:
        serve_api(out_file, text_file, port=args.port, watch_seconds=args.watch)
    elif args.benchmark:
        data = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else build_daily_catalog(out_file, text_file)
        run_benchmark(data)
    else:
        data = build_daily_catalog(out_file, text_file)
        print_summary(data)
        print(f"\nSaved catalog to: {out_file} and {text_file}")
