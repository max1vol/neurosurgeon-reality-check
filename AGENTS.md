# Repository guidance

- When asked to `push`, push to `origin/main`.
- Work directly on `main` and skip feature branches.
- Use `uv` to manage Python environments and run Python commands. Run `uv sync` and `uv run` from the relevant project directory. For standalone environments, use `uv venv` and `uv pip`.
- Run complex computations on Modal, including any CPU or GPU job that requires more than 2 GB of memory.
- Speed up large workloads by running many independent Modal jobs in parallel. Fan out parameter sweeps, simulations, and data shards across jobs.
