FROM node:22-slim AS frontend-builder
WORKDIR /ui
COPY frontend/package.json ./
RUN npm install --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY --from=frontend-builder /ui/dist ./frontend/dist
RUN pip install --no-cache-dir -e .

EXPOSE 8060
CMD ["ragcheck", "serve", "--host", "0.0.0.0", "--port", "8060"]
