FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /usr/local/bin/uv

ENV UV_PYTHON_DOWNLOADS=never \
 UV_LINK_MODE=copy \ 
 PATH="/app/.venv/bin:$PATH"
 

WORKDIR /app

COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev

COPY production_app ./production_app

COPY run.py ./

RUN python run.py train

EXPOSE 8000

CMD ["uvicorn" ,"production_app.api:app", "--host" ,"0.0.0.0","--port","8000" ]