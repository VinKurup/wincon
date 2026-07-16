FROM golang:1.26-alpine AS build
WORKDIR /src
COPY crawler/ ./crawler/
WORKDIR /src/crawler
RUN CGO_ENABLED=0 go build -o /crawler .

FROM alpine:3.20 AS crawler
WORKDIR /app
COPY --from=build /crawler /app/crawler
VOLUME /app/data
ENTRYPOINT ["/app/crawler"]

FROM python:3.12-slim AS retrain
WORKDIR /app
COPY pyproject.toml ./
COPY wincon/ ./wincon/
RUN pip install --no-cache-dir ".[model]"
ENV WINCON_DATA_DIR=/app/data
VOLUME /app/data
ENTRYPOINT ["wincon"]
CMD ["retrain"]
