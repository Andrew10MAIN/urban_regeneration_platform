"""
Reading configuration from the environment, with a .env file as the source.

The repository must not contain credentials, so every component — containers,
scripts and notebooks — takes them from the environment. Containers get them
from docker compose, which reads .env by itself. Notebooks run on the host,
where nothing loads that file, so they call load_env() first.

No third-party dependency: the parser below covers the subset of .env syntax
this project uses (KEY=VALUE, # comments, optional quotes).
"""

from __future__ import annotations

import os
from pathlib import Path


def find_repo_root(start: Path | None = None) -> Path:
    """Nearest parent directory that contains src/config — the repository root."""
    here = (start or Path.cwd()).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "src" / "config").is_dir():
            return candidate
    raise FileNotFoundError(
        f"Nie znaleziono katalogu repozytorium powyzej {here}")


def load_env(path: str | Path | None = None, *, override: bool = False) -> dict[str, str]:
    """
    Load .env into os.environ and return what it contained.

    Values already present in the environment win unless override=True: inside
    a container docker compose has already set them, and a stale .env copied
    into the image must not quietly replace them.

    A missing file is not an error — in the containers the variables come from
    compose, so there is nothing to read.
    """
    if path is None:
        try:
            path = find_repo_root() / ".env"
        except FileNotFoundError:
            return {}
    path = Path(path)
    if not path.is_file():
        return {}

    values: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key] = value
        if override or key not in os.environ:
            os.environ[key] = value
    return values


def database_url(*, host: str | None = None, port: str | None = None) -> str:
    """
    SQLAlchemy connection string, assembled from the environment.

    DATABASE_URL wins when set — that is how the containers receive it, with
    the host 'postgis' from the compose network. Otherwise the parts are read
    separately and default to the port published on the host, which is what a
    notebook needs.

    Raises when the password is missing rather than falling back to a value
    baked into the code: a default password in the repository is exactly what
    this module exists to remove.
    """
    load_env()

    url = os.environ.get("DATABASE_URL")
    if url:
        return url

    user = os.environ.get("DB_USER", "urban_user")
    password = os.environ.get("DB_PASSWORD")
    name = os.environ.get("DB_NAME", "urban_db")
    host = host or os.environ.get("DB_HOST_EXTERNAL", "localhost")
    port = port or os.environ.get("DB_PORT_EXTERNAL", "5433")

    if not password:
        raise RuntimeError(
            "Brak DB_PASSWORD. Skopiuj .env.example do .env i uzupelnij haslo, "
            "albo ustaw DATABASE_URL w srodowisku.")

    return f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{name}"
