# AIMee

Dual-process Matrix RP system built with a **Rust E2EE Gateway (`aimee-gateway`)** and a **Python RP Engine (`aimee-engine`)**.

## Architecture Boundary

- `gateway/` (`aimee-gateway`, Rust): Matrix protocol, `vodozemac` E2EE, hot/cold client pool (`<= 10` hot), 150ms `event_id` deduplication, media encryption/decryption, and local WebSocket IPC server.
- `engine/` (`aimee-engine`, Python 3.14 managed by `uv`): Control room commands, director arbitration, turn guard, OOC parsing, persona state machine, SQLite (`WAL` + `FTS5` + `sqlite-vec`) memory & lorebook, human-like actuation pipeline, and life-loop wake gate.
- `characters/`: Hot-reloadable character cards (`card.json`), schedules (`schedule.yaml`), avatars, and shared world `lorebook.yaml`.
- `data/`: Persistent runtime volumes (`crypto_stores/` owned by Rust, `aimee.db` owned by Python, `media_tmp/` shared).

## Quick Start (Local Development)

### 1. Python Engine (`uv` + Python 3.14)

```bash
cd engine
uv sync
uv run pytest
uv run aimee-engine
```

### 2. Rust Gateway

```bash
cd gateway
cargo check
cargo run
```

> **Note for 4C4G VPS deployment (Ubuntu 24.04 x86_64 / GLIBC 2.39)**:
> Do not run `cargo build` directly on the 4GB RAM VPS (`gateway/build.rs` also guards against `--features matrix` builds on `<5.5 GB` Linux hosts). Build the Linux `x86_64` Release binary offline on your Windows+WSL2 dev host or GitHub Actions, then upload the prebuilt artifact:
>
> ```powershell
> # Build release binary in local WSL Ubuntu-24.04 (pass -Matrix for matrix-sdk, -Offline for air-gapped vendor)
> .\scripts\build-gateway.ps1 -BootstrapRust
>
> # Optional: snapshot all crates into gateway/vendor/ for fully offline builds
> .\scripts\build-gateway.ps1 -Vendor -Offline
>
> # Upload prebuilt binary + SHA256 verification to target VPS (no cargo on VPS)
> .\scripts\deploy-gateway.ps1 -HostName your-vps-host -DryRun
> ```
