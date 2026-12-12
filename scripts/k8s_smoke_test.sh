#!/usr/bin/env bash
# Deploys the API to a throwaway kind cluster behind Envoy Gateway and sends a
# prediction through the gateway, with an API key. Used by CI; also runs locally with Docker,
# kind, kubectl and helm installed.
set -euo pipefail

IMAGE="${IMAGE:-titanic-prediction:local}"
CLUSTER="${CLUSTER:-titanic}"
ENVOY_GATEWAY_VERSION="${ENVOY_GATEWAY_VERSION:-v1.10.1}"

kind create cluster --name "$CLUSTER" --wait 120s

on_exit() {
  status=$?
  if [ "$status" -ne 0 ]; then
    echo "--- Failed; cluster state for debugging"
    kubectl get pods -A || true
    kubectl -n titanic describe gateway/titanic httproute/titanic-api || true
  fi
  [ -n "${PORT_FORWARD:-}" ] && kill "$PORT_FORWARD" 2>/dev/null
  kind delete cluster --name "$CLUSTER"
  exit "$status"
}
trap on_exit EXIT
kind load docker-image "$IMAGE" --name "$CLUSTER"

echo "--- Installing Envoy Gateway $ENVOY_GATEWAY_VERSION (includes the Gateway API CRDs)"
helm install eg oci://docker.io/envoyproxy/gateway-helm --version "$ENVOY_GATEWAY_VERSION" \
  --namespace envoy-gateway-system --create-namespace --wait --timeout 5m

echo "--- Deploying the API"
kubectl apply -k k8s
API_KEY=$(head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n')
kubectl -n titanic create secret generic titanic-api-keys --from-literal=API_KEYS="$API_KEY"
kubectl -n titanic set image deployment/titanic-api api="$IMAGE"
kubectl -n titanic rollout status deployment/titanic-api --timeout=180s

echo "--- Exposing it through the gateway"
kubectl apply -k k8s/gateway
# kind has no load balancer, so the Gateway never gets an external address and never
# reports Programmed. Wait until it is Accepted and its Envoy proxy is running, then
# reach the proxy with a port-forward.
kubectl -n titanic wait --for=condition=Accepted gateway/titanic --timeout=120s
kubectl -n titanic wait --for=condition=Accepted httproute/titanic-api --timeout=120s || true
OWNER=gateway.envoyproxy.io/owning-gateway-namespace=titanic,gateway.envoyproxy.io/owning-gateway-name=titanic
for _ in $(seq 1 60); do
  kubectl -n envoy-gateway-system get deployment --selector="$OWNER" -o name | grep -q . && break
  sleep 2
done
kubectl -n envoy-gateway-system wait --for=condition=Available deployment --selector="$OWNER" --timeout=180s
ENVOY_SERVICE=$(kubectl -n envoy-gateway-system get service --selector="$OWNER" \
  -o jsonpath='{.items[0].metadata.name}')
kubectl -n envoy-gateway-system port-forward "service/$ENVOY_SERVICE" 8080:80 >/dev/null &
PORT_FORWARD=$!

for _ in $(seq 1 30); do
  curl -sf localhost:8080/ready && break
  sleep 2
done
echo
PASSENGER='{"Pclass": 1, "Sex": "female", "Age": 38, "SibSp": 1, "Parch": 0, "Fare": 71.28, "Embarked": "C"}'
status_without_key=$(curl -s -o /dev/null -w '%{http_code}' -X POST localhost:8080/api/v1/predict \
  -H "Content-Type: application/json" -d "$PASSENGER")
echo "Without an API key: HTTP $status_without_key"
[ "$status_without_key" = 401 ]
curl -sf -X POST localhost:8080/api/v1/predict \
  -H "Content-Type: application/json" -H "X-API-Key: $API_KEY" -d "$PASSENGER"
echo
kubectl -n titanic get pods -o wide
echo "--- Smoke test passed"
