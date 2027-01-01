FROM golang:1.27 AS build
WORKDIR /src
COPY gpusim/main.go .
RUN CGO_ENABLED=0 go build -o /gpusim main.go

FROM gcr.io/distroless/static-debian12:nonroot
COPY --from=build /gpusim /gpusim
ENTRYPOINT ["/gpusim"]
