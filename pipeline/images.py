"""Image generation via the current DeAPI Images API (submit → poll → download)."""
from __future__ import annotations

import os
import random
import time
from pathlib import Path
from typing import Any

import httpx

# DeAPI's current model documentation uses the v2 Images API. The legacy
# /api/v1/client/txt2img route can reject current models with HTTP 422.
DEAPI_SUBMIT_URL = "https://api.deapi.ai/api/v2/images/generations"
DEAPI_JOBS_URL = "https://api.deapi.ai/api/v2/jobs"

STYLE_SUFFIX = (
    ", cinematic digital illustration, detailed scene art, strong composition, "
    "professional youtube visual quality, no text, no captions, no watermark, no logos"
)

DEFAULT_NEGATIVE = (
    "blurry, low quality, watermark, logo, text, title, signature, ugly, grainy, "
    "gore, blood, nudity, child-unsafe"
)


def full_visual_prompt(scene: str, style_suffix: str | None = None) -> str:
    """Combine the scene description with a channel-specific style suffix."""
    return f"{scene.strip()}{(style_suffix or STYLE_SUFFIX)}"


def _response_error(resp: httpx.Response, operation: str) -> RuntimeError:
    """Include the provider's validation detail without exposing request headers."""
    try:
        detail: Any = resp.json()
    except Exception:
        detail = resp.text[:2000]
    return RuntimeError(
        f"DeAPI {operation} failed (HTTP {resp.status_code}): {detail}"
    )


def _deapi_generate(
    prompt: str,
    *,
    api_key: str,
    width: int,
    height: int,
    model: str,
    max_polls: int = 60,
    poll_interval: float = 3.0,
) -> bytes:
    """Submit image job, poll until terminal status, then download the image."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    payload = {
        "model": model,
        "prompt": prompt,
        "width": width,
        "height": height,
        "steps": 4,
        "seed": random.randint(1, 999999),
    }

    with httpx.Client(timeout=60.0) as client:
        # Submit. Retry only rate limits and transient server errors.
        data = None
        for submit_try in range(5):
            resp = client.post(DEAPI_SUBMIT_URL, json=payload, headers=headers)
            if resp.status_code == 429 or resp.status_code >= 500:
                if submit_try == 4:
                    raise _response_error(resp, "submit")
                wait = min(15 * (submit_try + 1), 60)
                print(f"      DeAPI HTTP {resp.status_code} — retrying in {wait}s "
                      f"(try {submit_try + 1}/5)…")
                time.sleep(wait)
                continue
            if not resp.is_success:
                raise _response_error(resp, "submit")
            try:
                data = resp.json()
            except Exception as exc:
                raise RuntimeError(f"DeAPI submit returned invalid JSON: {resp.text[:1000]}") from exc
            break

        if not isinstance(data, dict):
            raise RuntimeError(f"Unexpected DeAPI submit response: {data}")
        job_data = data.get("data") if isinstance(data.get("data"), dict) else data
        request_id = job_data.get("request_id") or job_data.get("id")
        if not request_id:
            raise RuntimeError(f"No request_id in DeAPI response: {data}")
        print(f"      DeAPI submitted (id: {request_id})")

        # Current v2 API polls /jobs/{request_id}; terminal states are done/error.
        for attempt in range(1, max_polls + 1):
            time.sleep(poll_interval)
            poll_resp = client.get(
                f"{DEAPI_JOBS_URL}/{request_id}",
                headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
                timeout=30.0,
            )
            if not poll_resp.is_success:
                if poll_resp.status_code == 429 or poll_resp.status_code >= 500:
                    print(f"      DeAPI poll HTTP {poll_resp.status_code}; retrying…")
                    continue
                raise _response_error(poll_resp, "poll")

            try:
                poll_data = poll_resp.json()
            except Exception as exc:
                raise RuntimeError(f"DeAPI poll returned invalid JSON: {poll_resp.text[:1000]}") from exc
            result = poll_data.get("data") if isinstance(poll_data.get("data"), dict) else poll_data
            status = str(result.get("status", "")).lower()

            if status in ("done", "completed", "success"):
                image_url = (
                    result.get("result_url")
                    or result.get("image_url")
                    or result.get("url")
                )
                # Some responses wrap output data one level deeper.
                if not image_url and isinstance(result.get("result"), dict):
                    image_url = result["result"].get("url") or result["result"].get("result_url")
                if not image_url:
                    raise RuntimeError(f"DeAPI job completed but no image URL was returned: {poll_data}")
                img_resp = client.get(image_url, timeout=60.0)
                if not img_resp.is_success:
                    raise _response_error(img_resp, "image download")
                print(f"      DeAPI done (polled {attempt}x)")
                return img_resp.content

            if status in ("error", "failed"):
                raise RuntimeError(f"DeAPI image job failed: {poll_data}")

        raise RuntimeError(f"DeAPI timed out after {max_polls} polls for {request_id}")


def save_scene_image(
    index: int,
    prompt: str,
    out_path: Path,
    *,
    width: int = 768,
    height: int = 768,
    negative: str = DEFAULT_NEGATIVE,
) -> tuple[str, str]:
    """Generate and save one image. Returns (status, detail)."""
    api_key = os.environ.get("DEAPI_TOKEN", "").strip()
    if not api_key:
        return "fail", "DEAPI_TOKEN not set"

    model = os.environ.get("DEAPI_MODEL", "Flux_2_Klein_4B_BF16")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        img_bytes = _deapi_generate(
            prompt,
            api_key=api_key,
            width=width,
            height=height,
            model=model,
        )
        out_path.write_bytes(img_bytes)
        return "ok", "deapi"
    except Exception as e:
        return "fail", str(e)
