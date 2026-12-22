# Minimal image to run the SQL-lessons promotion gate as a K8s CronJob.
#
# Build:
#   docker build -t <registry>/sql-lessons-promote:0.1.0 -f deploy/Dockerfile .
#
# The script only needs the repo's httpx2 client (docker/requirements.txt
# pins httpx2>=2.12.0) plus the standard library.

# Digest-pinned to the same base the app image uses (docker/Dockerfile).
FROM python:3.14.10-slim-trixie@sha256:22eafb370920ad8b429e0aec3fff433e0669968519f5d60469d83729c138b28b

RUN pip install --no-cache-dir "httpx2>=2.12.0,<3" \
    && rm -rf /root/.cache/pip

# Non-root runtime user (UID/GID 10001); /app is owned by it.
RUN groupadd -g 10001 app \
    && useradd -u 10001 -g app -m -s /bin/sh app

WORKDIR /app
COPY --chown=10001:10001 promote.py /app/promote.py

USER 10001

# Validate the script parses as the runtime user (fast failure in cron; also
# proves the non-root user can read /app/promote.py).
RUN python -c "import ast; ast.parse(open('/app/promote.py').read())"

ENTRYPOINT ["python", "/app/promote.py"]
