# Образ сервиса мониторинга ML-модели с пакетным менеджером uv
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app

# Сначала копируем метаданные и lock-файл для кеширования слоёв зависимостей
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY monitoring ./monitoring

RUN uv sync --frozen --no-dev

EXPOSE 8000

# По умолчанию запускаем сервис в режиме дрифта, чтобы в Prometheus сразу проверялось срабатывание алертов
CMD ["uv", "run", "dz04", "--serve", "--host", "0.0.0.0", "--port", "8000", "--initial-mode", "drifted"]
