"""Batch provision Tuwunel Matrix accounts using Registration Token.

Registers system admin (@aimee-admin) and characters under characters/,
sets display names, uploads PNG avatars, and saves reusable session
credentials into data/crypto_stores/accounts.json (never logged to stdout).

Usage:
    cd engine
    uv run python scripts/provision_accounts.py
    uv run python scripts/provision_accounts.py --sync-profile
    uv run python scripts/provision_accounts.py --only aimee-admin,test-luna,test-kai
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import secrets
import struct
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aimee.config import Settings
from aimee.persona.loader import PersonaLoader


@dataclass(slots=True)
class AccountSpec:
    localpart: str
    display_name: str
    role: str
    avatar_path: Path


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def generate_badge_png(seed_text: str, size: int = 128) -> bytes:
    """Generates a deterministic 128x128 RGBA gradient badge PNG using stdlib only."""
    digest = hashlib.sha256(seed_text.encode("utf-8")).digest()
    r1, g1, b1 = 60 + digest[0] % 140, 60 + digest[1] % 140, 80 + digest[2] % 140
    r2, g2, b2 = 40 + digest[3] % 120, 70 + digest[4] % 140, 100 + digest[5] % 140

    cx = cy = (size - 1) / 2.0
    radius_outer = size * 0.44
    radius_inner = size * 0.22

    rows: list[bytes] = []
    for y in range(size):
        row = bytearray([0])  # filter type 0
        for x in range(size):
            t = (x + y) / (2.0 * (size - 1))
            r = int(r1 * (1 - t) + r2 * t)
            g = int(g1 * (1 - t) + g2 * t)
            b = int(b1 * (1 - t) + b2 * t)
            dist = ((x - cx) ** 2 + (y - cy) ** 2) ** 0.5
            if radius_inner < dist < radius_outer:
                r = min(255, r + 45)
                g = min(255, g + 45)
                b = min(255, b + 45)
            row.extend((r, g, b, 255))
        rows.append(bytes(row))

    raw_data = b"".join(rows)
    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(raw_data, level=6))
        + _png_chunk(b"IEND", b"")
    )


def ensure_avatar_file(path: Path, seed_text: str) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(generate_badge_png(seed_text))
    return path


def build_account_specs(
    settings: Settings,
    *,
    include_admin: bool = True,
    only_filter: set[str] | None = None,
) -> list[AccountSpec]:
    specs: list[AccountSpec] = []
    if include_admin:
        admin_avatar = Path(__file__).resolve().parent / "assets" / "aimee-admin.png"
        specs.append(
            AccountSpec(
                localpart="aimee-admin",
                display_name="AIMee 控制台",
                role="admin",
                avatar_path=ensure_avatar_file(admin_avatar, "aimee-admin"),
            )
        )

    loader = PersonaLoader(settings.characters_dir)
    for char in loader.load_all_characters().values():
        localpart = char.account_id.lstrip("@").split(":", 1)[0] or char.slug
        avatar_path = char.avatar_path or (settings.characters_dir / char.slug / "avatar.png")
        specs.append(
            AccountSpec(
                localpart=localpart,
                display_name=char.display_name,
                role="character",
                avatar_path=ensure_avatar_file(avatar_path, localpart),
            )
        )

    if only_filter:
        normalized = {item.lstrip("@").split(":", 1)[0] for item in only_filter}
        specs = [s for s in specs if s.localpart in normalized]
    return specs


async def register_with_uiaa(
    client: httpx.AsyncClient,
    *,
    base_url: str,
    reg_token: str,
    username: str,
    password: str,
) -> dict[str, Any]:
    reg_url = f"{base_url}/_matrix/client/v3/register"
    base_payload: dict[str, Any] = {
        "username": username,
        "password": password,
        "initial_device_display_name": "aimee-gateway",
        "inhibit_login": False,
    }

    # Attempt registration-token auth directly; handle UIAA 401 session + multi-stage flows.
    payload: dict[str, Any] = {
        **base_payload,
        "auth": {
            "type": "m.login.registration_token",
            "token": reg_token,
        },
    }
    resp = await client.post(reg_url, json=payload)

    for _ in range(3):
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code != 401:
            break

        body = resp.json()
        session = body.get("session")
        completed = set(body.get("completed", []))
        flows = body.get("flows", [])

        next_stage: str | None = None
        for flow in flows:
            stages = flow.get("stages", [])
            for stage in stages:
                if stage not in completed:
                    next_stage = stage
                    break
            if next_stage:
                break

        if next_stage == "m.login.registration_token" or next_stage is None:
            auth_obj: dict[str, Any] = {
                "type": "m.login.registration_token",
                "token": reg_token,
            }
        elif next_stage == "m.login.dummy":
            auth_obj = {"type": "m.login.dummy"}
        else:
            raise RuntimeError(f"Unsupported UIAA registration stage '{next_stage}': {body}")

        if session:
            auth_obj["session"] = session
        resp = await client.post(reg_url, json={**base_payload, "auth": auth_obj})

    if resp.status_code == 200:
        return resp.json()

    err_body = resp.text
    raise httpx.HTTPStatusError(
        f"Registration failed ({resp.status_code}) for '{username}': {err_body}",
        request=resp.request,
        response=resp,
    )


async def sync_profile(
    client: httpx.AsyncClient,
    *,
    base_url: str,
    user_id: str,
    access_token: str,
    display_name: str,
    avatar_path: Path,
) -> str | None:
    headers = {"Authorization": f"Bearer {access_token}"}
    quoted_uid = quote(user_id, safe="")

    dn_resp = await client.put(
        f"{base_url}/_matrix/client/v3/profile/{quoted_uid}/displayname",
        headers=headers,
        json={"displayname": display_name},
    )
    dn_resp.raise_for_status()

    if not avatar_path.exists():
        return None

    suffix = avatar_path.suffix.lower()
    mime = "image/png" if suffix == ".png" else ("image/webp" if suffix == ".webp" else "image/jpeg")
    up_resp = await client.post(
        f"{base_url}/_matrix/media/v3/upload",
        params={"filename": avatar_path.name},
        headers={**headers, "Content-Type": mime},
        content=avatar_path.read_bytes(),
    )
    up_resp.raise_for_status()
    mxc_uri: str = up_resp.json()["content_uri"]

    av_resp = await client.put(
        f"{base_url}/_matrix/client/v3/profile/{quoted_uid}/avatar_url",
        headers=headers,
        json={"avatar_url": mxc_uri},
    )
    av_resp.raise_for_status()
    return mxc_uri


async def provision_all(
    settings: Settings,
    specs: list[AccountSpec],
    *,
    sync_existing_profile: bool = False,
    dry_run: bool = False,
) -> dict[str, dict[str, str]]:
    base_url = settings.homeserver_url.rstrip("/")
    settings.credentials_path.parent.mkdir(parents=True, exist_ok=True)

    existing: dict[str, dict[str, str]] = {}
    if settings.credentials_path.exists():
        existing = json.loads(settings.credentials_path.read_text(encoding="utf-8"))

    by_localpart = {uid.lstrip("@").split(":", 1)[0]: uid for uid in existing}

    if dry_run:
        for spec in specs:
            status = "existing" if spec.localpart in by_localpart else "would_register"
            print(f"[dry-run:{status}] @{spec.localpart} name='{spec.display_name}' avatar={spec.avatar_path}")
        return existing

    if not settings.tuwunel_reg_token:
        raise SystemExit("AIMEE_TUWUNEL_REG_TOKEN is required in .env")

    async with httpx.AsyncClient(timeout=30.0) as client:
        for spec in specs:
            if spec.localpart in by_localpart:
                uid = by_localpart[spec.localpart]
                if sync_existing_profile:
                    mxc = await sync_profile(
                        client,
                        base_url=base_url,
                        user_id=uid,
                        access_token=existing[uid]["access_token"],
                        display_name=spec.display_name,
                        avatar_path=spec.avatar_path,
                    )
                    print(f"[synced] {uid} displayname='{spec.display_name}' avatar={mxc}")
                else:
                    print(f"[skip] {uid} already in accounts.json")
                continue

            password = secrets.token_urlsafe(24)
            reg_data = await register_with_uiaa(
                client,
                base_url=base_url,
                reg_token=settings.tuwunel_reg_token,
                username=spec.localpart,
                password=password,
            )
            user_id = reg_data["user_id"]
            access_token = reg_data["access_token"]
            device_id = reg_data["device_id"]

            mxc = await sync_profile(
                client,
                base_url=base_url,
                user_id=user_id,
                access_token=access_token,
                display_name=spec.display_name,
                avatar_path=spec.avatar_path,
            )

            existing[user_id] = {
                "user_id": user_id,
                "device_id": device_id,
                "access_token": access_token,
                "password": password,
                "homeserver_url": base_url,
                "role": spec.role,
                "display_name": spec.display_name,
                "avatar_mxc": mxc or "",
            }
            print(f"[ok] registered {user_id} (device={device_id}, displayname='{spec.display_name}', avatar={mxc})")

    settings.credentials_path.write_text(
        json.dumps(existing, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved {len(existing)} account(s) to {settings.credentials_path}")
    return existing


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Provision Matrix accounts on Tuwunel.")
    parser.add_argument("--only", default="", help="Comma-separated localparts or MXIDs to provision.")
    parser.add_argument("--no-admin", action="store_true", help="Skip @aimee-admin provisioning.")
    parser.add_argument("--sync-profile", action="store_true", help="Re-apply displayname & avatar for existing accounts.")
    parser.add_argument("--dry-run", action="store_true", help="Preview accounts without calling Tuwunel.")
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    settings = Settings()
    only = {s.strip() for s in args.only.split(",") if s.strip()} or None
    specs = build_account_specs(settings, include_admin=not args.no_admin, only_filter=only)
    if not specs:
        raise SystemExit("No matching account specs found.")
    await provision_all(
        settings,
        specs,
        sync_existing_profile=args.sync_profile,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    asyncio.run(main())
