# AIMee Engineering & AI Agent Guidelines

> Tier-0 context doc (always loaded). Keep this file concise, authoritative, and strictly synchronized with `docs/`.

## 1. Layered Context Loading Strategy (On-Demand)

Do **not** scan the entire repo or read all docs upfront. Load context in tiers:

1. **Tier 0 (Always)**: Read this file (`AGENTS.md`). If performing server/VPS ops, also read gitignored `AGENTS.local.md` (if present; never commit or quote its secrets).
2. **Tier 1 (Core — load only what matches the task)**:
   - [docs/CODE_MAP.md](docs/CODE_MAP.md): Locate files & symbols for any task (start here for navigation).
   - [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): System topology, process boundaries, end-to-end data flows.
   - [docs/CONTRACTS.md](docs/CONTRACTS.md): IPC WS JSON schemas, SQLite schema, character/schedule/lorebook schemas, Control Room/OOC syntax, env vars.
   - [docs/DECISIONS.md](docs/DECISIONS.md): Locked architectural decisions (`DEC-01`..`DEC-14`) and invariants.
   - [docs/STATUS.md](docs/STATUS.md): Current milestone state, verified capabilities, and stubbed/unimplemented items.
3. **Tier 2 (Module Deep-Dives — load only the affected module before reading/editing source)**:
   - [docs/modules/gateway.md](docs/modules/gateway.md): Rust `aimee-gateway` (Matrix E2EE, pool, 150ms dedup, IPC server, offline builds).
   - [docs/modules/engine-core.md](docs/modules/engine-core.md): `AimeeEngine` orchestration, concurrency/echo/burst guards, Control Room, Actuation, provisioning.
   - [docs/modules/director-and-llm.md](docs/modules/director-and-llm.md): Stage-1/2 `DirectorArbiter`, `TurnGuard`, `((OOC))`, prompt assembly & LLM client.
   - [docs/modules/persona-and-lifeloop.md](docs/modules/persona-and-lifeloop.md): SillyTavern loader, `IdentityMapper`, async `PersonaStateMachine`, schedules & `WakeGateLoop`.
   - [docs/modules/memory-and-lorebook.md](docs/modules/memory-and-lorebook.md): SQLite WAL/FTS5/`sqlite-vec`, `EmbeddingProvider`, dynamic lorebook, 30m `IdleSummarizer`.

## 2. Privacy & Sanitized Commits (脱敏提交铁律)

- **Zero private or environment-specific data in Git**: Never commit personal Matrix domains, VPS hostnames/aliases, IP addresses, real user IDs, real room IDs, registration tokens, `access_token`, passwords, LLM/TTS API keys, `.env`, `data/crypto_stores/*`, `data/aimee.db`, or build artifacts (`dist/`).
- **Use generic placeholders everywhere**:
  - Docs, scripts, `.env.example`, and tests must only use generic placeholders (`matrix.example.com`, `matrix.yourdomain.com`, `your-vps-host`, `@you:matrix.example.com`).
  - Character configs (`characters/*/card.json`, `schedule.yaml`) must use bare localparts (e.g. `"@test-luna"`), which `PersonaLoader` resolves dynamically at runtime using `AIMEE_HOMESERVER_URL` from `.env`.
- **Mandatory pre-commit audit**: Before every `git commit`, inspect `git status` and `git diff --cached` to confirm no secrets, personal domains, or server identifiers are staged.
- **Local private ops memo**: Keep environment-specific deployment notes (SSH host alias, remote paths, container layout, live room/account conventions) in gitignored `AGENTS.local.md` in the repo root. Read `AGENTS.local.md` if present before running server/ops tasks, and never commit it.

## 3. Mandatory Documentation Sync After Code Changes (代码修改后同步文档)

After completing any code, schema, protocol, config, or architecture change, **you MUST update every affected document before committing**:

| What Changed | Required Doc Updates |
|---|---|
| Added/renamed/removed files or core symbols | `docs/CODE_MAP.md` + affected `docs/modules/*.md` |
| Changed IPC events/actions, DB schema/migrations, card/schedule/lorebook format, Control Room/OOC commands, or env vars | `docs/CONTRACTS.md` + affected `docs/modules/*.md` |
| Changed process boundaries, data flows, concurrency locks, or deploy topology | `docs/ARCHITECTURE.md` + `docs/DECISIONS.md` (if a decision changed) |
| Completed a stubbed feature, added a new capability, or discovered a bug/limitation | `docs/STATUS.md` + affected `docs/modules/*.md` |
| Changed engineering rules, verification commands, or doc layout | `AGENTS.md` |

Keep updates concise, code-grounded, and free of large source quotes or secrets.

## 4. Architecture & Build Boundaries

- **Directory naming**: Never add language suffixes to business directories (keep `gateway/` and `engine/`).
- **Process isolation**:
  - `gateway/` (Rust) owns Matrix protocol, `vodozemac` E2EE, SQLite Crypto Store, hot/cold pool (`<= 10` hot), 150ms event deduplication, and local WS IPC. Never re-login with password on restart; always restore persisted `MatrixSession`.
  - `engine/` (Python 3.14 managed by `uv`) owns director arbitration, persona state machine, SQLite (WAL + FTS5 + `sqlite-vec`) memory, LLM calls, and humanized actuation. Never touch raw E2EE or Olm state.
- **Offline Rust Release builds**: Never run `cargo build` (especially `--features matrix`) on a 4C4G VPS (`gateway/build.rs` also guards `< 5500 MB` RAM Linux hosts). Always build Linux `x86_64` Release binaries offline via `./scripts/build-gateway.ps1 -Matrix` (WSL2 / CI) and deploy prebuilt artifacts via `./scripts/deploy-gateway.ps1`.

## 5. Verification, Commit & Push Workflow (修改后及时分批提交并推送)

- **Standard verification commands**:
  - Rust gateway: `cd gateway && cargo test`
  - Python lint & tests: `cd engine && uv run ruff check . && uv run pytest -v`
- **Commit & push promptly once verified**: After completing a feature, bug fix, refactor, or doc update, syncing affected docs, passing the pre-commit privacy audit, and confirming lint/tests pass, commit immediately and push (`git push`) rather than leaving a dirty working tree or unpushed commits.
- **Keep commits scoped and batched**: Split unrelated changes into logical, reviewable commits (e.g., `gateway/`, `engine/`, `scripts/`, `docs/`) using Conventional Commits (`feat(...)`, `fix(...)`, `chore(...)`, `ci(...)`, `docs(...)`).
