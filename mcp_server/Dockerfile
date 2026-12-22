FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:${PATH}"

# A version tag, not :latest, so a rebuild is the same uv and Dependabot proposes the bump.
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /bin/

WORKDIR /app

COPY mcp_server/pyproject.toml ./
RUN uv sync

COPY mcp_server/server.py mcp_server/bearer.py mcp_server/test_bearer.py ./
# The bearer check's tests (standard library only) run on every build, so a broken check never ships.
RUN python -m unittest -q test_bearer

# Stateless, so it runs as an unprivileged user with nothing to own.
USER nobody

EXPOSE 8001

# The port answers: an HTTP check would need the bearer token.
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import socket; socket.create_connection(('127.0.0.1', 8001), 3).close()"]

CMD ["python", "server.py"]
