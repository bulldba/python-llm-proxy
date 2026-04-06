# Deployment Guide

## Docker

### Build

```bash
docker build -t llm-proxy:latest .
```

### Run

```bash
docker run -p 8080:8080 \
  -v $(pwd)/config/config.yaml:/app/config/config.yaml \
  llm-proxy:latest
```

## pip Install

```bash
pip install .
llm-proxy --config config/config.yaml
```

## Kubernetes

### Deploy with Docker Image

1. Build and push the Docker image to your registry.
2. Create a ConfigMap or Secret for `config.yaml`.
3. Deploy with a standard Deployment manifest.

### Managing Secrets

For production, avoid putting `backend_api_key` in plain config files. Instead:

1. Create a Kubernetes Secret:
   ```bash
   kubectl create secret generic llm-proxy-tokens \
     --from-literal=openai-token=sk-your-token
   ```

2. Mount the secret as an environment variable and reference it from a custom config, or use an init container to inject tokens into the config file.

## Health Checks

The proxy exposes `/healthz` on the configured port. Use this for liveness and readiness probes.

```bash
curl http://localhost:8080/healthz
# ok
```

## Resource Requirements

The proxy is lightweight. Typical resource usage:

| | CPU | Memory |
|---|---|---|
| Idle | ~10m | ~30Mi |
| Under load | ~100m | ~80Mi |
