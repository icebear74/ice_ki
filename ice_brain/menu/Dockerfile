FROM python:3.11-slim
WORKDIR /app
COPY menu/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY menu /app/menu
COPY comfyui_webui/deploy/models.json /app/menu/catalogs/images.json
COPY moe_chat/models.json /app/menu/catalogs/chat.json
USER 10001:10001
EXPOSE 8000
CMD ["uvicorn", "menu.app:app", "--host", "0.0.0.0", "--port", "8000"]
