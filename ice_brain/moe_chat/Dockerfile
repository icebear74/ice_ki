FROM alpine/git:2.47.2 AS source
ARG LLAMA_REV=7b923e60af99239b876f33c192b736623ab573cf
WORKDIR /src
RUN git init . \
    && git remote add origin https://github.com/ggml-org/llama.cpp.git \
    && git fetch --depth 1 origin "$LLAMA_REV" \
    && git checkout --detach FETCH_HEAD

FROM node:24-bookworm AS web
WORKDIR /src
COPY --from=source /src/ .
WORKDIR /src/ui/apps/chat
RUN mv src/lib/components/app/chat/ChatForm/ChatFormActions/ChatFormActionReasoning.svelte \
       src/lib/components/app/chat/ChatForm/ChatFormActions/ChatFormActionReasoningMenu.svelte
COPY ChatFormActionReasoning.svelte src/lib/components/app/chat/ChatForm/ChatFormActions/ChatFormActionReasoning.svelte
RUN npm ci && VITE_PUBLIC_HUGGING_FACE=false npm run build

FROM nvidia/cuda:12.8.1-devel-ubuntu22.04 AS build
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    build-essential cmake git libssl-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY --from=source /src/ .
COPY --from=web /src/ui/apps/chat/dist/ ./ui/apps/chat/dist/
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=60 -DGGML_NATIVE=OFF \
    -DLLAMA_OPENSSL=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined \
    && cmake --build build --target llama-server -j4

FROM nvidia/cuda:12.8.1-runtime-ubuntu22.04
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    ca-certificates libssl3 libgomp1 python3 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /src/build/bin/ /app/
COPY start_preloaded.py /app/start_preloaded.py
ENV LD_LIBRARY_PATH=/app:/usr/local/nvidia/lib64:/usr/local/nvidia/lib \
    LLAMA_CACHE=/data/cache \
    HOME=/data
USER 10001:10001
EXPOSE 8080
ENTRYPOINT ["python3", "/app/start_preloaded.py"]
