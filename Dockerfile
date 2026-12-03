# syntax=docker/dockerfile:1
# Ultra-light Kestrel Runtime Container (~25 MB final image vs 15 GB RL stacks)

FROM rust:1.83-bookworm AS builder
WORKDIR /src
COPY Cargo.toml ./
COPY crates ./crates
RUN cargo build --release --bin kestrel

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates python3 && rm -rf /var/lib/apt/lists/*
COPY --from=builder /src/target/release/kestrel /usr/local/bin/kestrel
EXPOSE 7890
ENTRYPOINT ["/usr/local/bin/kestrel"]
CMD ["daemon", "--host", "0.0.0.0", "--port", "7890"]
