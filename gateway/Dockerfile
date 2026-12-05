# Multi-stage build for Linux x86_64 release (run on dev host or CI, NEVER on 4C4G VPS)
FROM ubuntu:24.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl build-essential pkg-config libssl-dev cmake clang \
    && rm -rf /var/lib/apt/lists/*

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
ENV PATH="/root/.cargo/bin:${PATH}"

WORKDIR /build
COPY Cargo.toml Cargo.lock build.rs ./
COPY src ./src

# Pass `--build-arg CARGO_FEATURES="--features matrix"` when building with full matrix-sdk
ARG CARGO_FEATURES=""
RUN cargo build --release --locked ${CARGO_FEATURES}

FROM ubuntu:24.04 AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates libssl3 wget \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /build/target/release/aimee-gateway /usr/local/bin/aimee-gateway

EXPOSE 8765
ENTRYPOINT ["aimee-gateway"]
