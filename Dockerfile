FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts ./scripts
RUN pip install --no-cache-dir . \
 && python scripts/generate_sample_data.py --orders 50000 --out data/raw \
 && python scripts/load_warehouse.py --raw data/raw --db data/warehouse.duckdb \
 && rm -rf data/raw
ENV RETAIL_MCP_DB=/app/data/warehouse.duckdb
EXPOSE 8000
CMD ["retail-mcp", "--http"]
