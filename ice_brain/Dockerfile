FROM node:24-bookworm AS webdeps
WORKDIR /deps
RUN npm install --ignore-scripts --no-audit --no-fund --save-exact marked@12.0.2 dompurify@3.5.2

FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    HF_HOME=/data/huggingface ICE_BRAIN_LOG_DIR=/tmp/ice-brain
COPY requirements.runtime.txt /app/requirements.runtime.txt
RUN pip install --no-cache-dir 'https://download.pytorch.org/whl/cpu/torch-2.12.1%2Bcpu-cp311-cp311-manylinux_2_28_x86_64.whl#sha256=04cd8b002c03dd6a246fbb4ae5abf1edd42adf0a9929ad82162c973e5737b5ac' \
    && pip install --no-cache-dir -r /app/requirements.runtime.txt \
    && mkdir -p /tmp/ice-brain /data/huggingface \
    && chown -R 10001:10001 /tmp/ice-brain /data
RUN useradd --system --uid 10001 --home-dir /tmp/ice-brain --no-create-home --shell /usr/sbin/nologin ice-brain
COPY server.py models.py llm_manager.py remote_llm.py cpu_llm.py router.py /app/
COPY config.runtime.py /app/config.py
COPY db /app/db
COPY tools /app/tools
COPY workers /app/workers
COPY web /app/web
COPY --from=webdeps /deps/node_modules/marked/marked.min.js /app/web/vendor/marked.min.js
COPY --from=webdeps /deps/node_modules/marked/LICENSE.md /app/web/vendor/marked-LICENSE.md
COPY --from=webdeps /deps/node_modules/dompurify/dist/purify.min.js /app/web/vendor/purify.min.js
COPY --from=webdeps /deps/node_modules/dompurify/LICENSE /app/web/vendor/purify-LICENSE
USER 10001:10001
EXPOSE 8000
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
