FROM golang:1.26-alpine AS build
WORKDIR /src
COPY crawler/ ./crawler/
WORKDIR /src/crawler
RUN CGO_ENABLED=0 go build -o /crawler .

FROM alpine:3.20
WORKDIR /app
COPY --from=build /crawler /app/crawler
VOLUME /app/data
ENTRYPOINT ["/app/crawler"]
