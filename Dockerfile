# Forecasting service image: src/api/, the numpy forecast core
# src/vol1_core/, and their pinned dependency closure.
#
# Only those two packages are copied from the repo, with LICENSE and NOTICE,
# so the image cannot import fitting or research code: a module-level import
# of it fails at start-up, and a function-level one fails its request.
# src/api/ carries the served-models artifact;
# without it the service refuses to start unless QUANT_BTC_VOL1_MODELS names
# another file. No credentials enter the build (.dockerignore is an allowlist).

# 3.11.18 is CI's interpreter (its floating `setup-python '3.11'` resolves to
# it) and the one requirements.lock.pyversion records. The 3.11.17 tag is
# retired: it is no longer rebuilt, and its last build still carries four HIGH
# Debian findings that have fixes. This digest is the 3.11.18 tag's build of
# 2026-11-05, the newest at least 14 days old on 2026-12-02. It fixes apt; the
# two HIGH findings it still carries (zlib1g, libzstd1) are excepted, with
# reasons and an expiry, in .trivyignore. The digest pins the exact base;
# change the tag and the digest together.
FROM python:3.11.18-slim-trixie@sha256:07d4824036af339fa1b6ef769cc99d9c10a141769538b52b3b597c84f7a7b535

# The code is MIT; the served artifact, computed from Binance market data, is
# CC BY-NC-SA 4.0 (NOTICE). Both files ship in /app, next to the code.
LABEL org.opencontainers.image.licenses="MIT AND CC-BY-NC-SA-4.0"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Fixed UID/GID, so ownership is the same on every host; no login shell, no home.
ARG APP_UID=10001
RUN groupadd --system --gid "${APP_UID}" app \
    && useradd --system --uid "${APP_UID}" --gid app --no-create-home \
        --shell /usr/sbin/nologin app

WORKDIR /app

# --no-deps + pip check: requirements-api.txt must be the full closure. Then
# the installers leave: the runtime needs none of pip, setuptools and wheel,
# and setuptools' vendored copies of jaraco.context and wheel carry two HIGH
# findings in the base.
COPY requirements-api.txt .
RUN pip install --no-cache-dir --disable-pip-version-check --no-deps \
        -r requirements-api.txt \
    && pip check \
    && pip uninstall --yes --disable-pip-version-check pip setuptools wheel

# Copied as root and left read-only to the app user.
COPY src/__init__.py src/__init__.py
COPY src/vol1_core/ src/vol1_core/
COPY src/api/ src/api/
COPY LICENSE NOTICE ./

USER app
EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"]

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
