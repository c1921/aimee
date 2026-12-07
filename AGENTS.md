# AIMee Engineering & Agent Guidelines

## 1. Privacy & Sanitized Commits (脱敏提交铁律)

- **Zero private or environment-specific data in Git**: Never commit personal Matrix domains, VPS hostnames/aliases, IP addresses, real user IDs, real room IDs, registration tokens, `access_token`, passwords, LLM/TTS API keys, `.env`, `data/crypto_stores/*`, `data/aimee.db`, or build artifacts (`dist/`).
- **Use generic placeholders everywhere**:
  - Docs, scripts, `.env.example`, and tests must only use generic placeholders (`matrix.example.com`, `matrix.yourdomain.com`, `your-vps-host`, `@you:matrix.example.com`).
  - Character configs (`characters/*/card.json`, `schedule.yaml`) must use bare localparts (e.g. `"@test-luna"`), which `PersonaLoader` resolves dynamically at runtime using `AIMEE_HOMESERVER_URL` from `.env`.
- **Mandatory pre-commit audit**: Before every `git commit`, inspect `git status` and `git diff --cached` to confirm no secrets, personal domains, or server identifiers are staged.
- **Local private ops memo**: Keep environment-specific deployment notes (SSH host alias, remote paths, container layout, live room/account conventions) in gitignored `AGENTS.local.md` in the repo root. Read `AGENTS.local.md` if present before running server/ops tasks, and never commit it.

## 2. Commit & Push After Changes (修改后及时分批提交并推送)

- **Commit & push promptly once verified**: After completing a feature, bug fix, or refactor, passing the pre-commit privacy audit, and confirming lint/tests pass (`cargo test`, `uv run ruff check .`, `uv run pytest -v`), commit the changes immediately and push to the configured remote (`git push`) rather than leaving a dirty working tree or unpushed local commits.
- **Keep commits scoped and batched**: Split unrelated changes into logical, reviewable commits (e.g., `gateway/`, `engine/`, `scripts/`, `docs/`) using Conventional Commits (`feat(...)`, `fix(...)`, `chore(...)`, `ci(...)`, `docs(...)`).

## 3. Architecture & Build Boundaries

- **Directory naming**: Never add language suffixes to business directories (keep `gateway/` and `engine/`).
- **Process isolation**:
  - `gateway/` (Rust) owns Matrix protocol, `vodozemac` E2EE, SQLite Crypto Store, hot/cold pool (`<= 10` hot), 150ms event deduplication, and local WS IPC. Never re-login with password on restart; always restore persisted `MatrixSession`.
  - `engine/` (Python 3.14 managed by `uv`) owns director arbitration, persona state machine, SQLite (WAL + FTS5 + `sqlite-vec`) memory, LLM calls, and humanized actuation. Never touch raw E2EE or Olm state.
- **Offline Rust Release builds**: Never run `cargo build` (especially `--features matrix`) on a 4C4G VPS. Always build Linux `x86_64` Release binaries offline via `./scripts/build-gateway.ps1 -Matrix` (WSL2 / CI) and deploy prebuilt artifacts.
