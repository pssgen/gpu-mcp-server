FROM --platform=$BUILDPLATFORM golang:1.27 AS build
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY main.go ./
COPY internal ./internal
ARG TARGETOS TARGETARCH VERSION=dev
RUN CGO_ENABLED=0 GOOS=$TARGETOS GOARCH=$TARGETARCH \
    go build -trimpath -ldflags "-s -w -X main.version=$VERSION" -o /gpu-mcp-server .

# nvidia-smi is injected by the NVIDIA container toolkit and needs glibc.
FROM gcr.io/distroless/base-debian12:nonroot
COPY --from=build /gpu-mcp-server /gpu-mcp-server
ENTRYPOINT ["/gpu-mcp-server"]
