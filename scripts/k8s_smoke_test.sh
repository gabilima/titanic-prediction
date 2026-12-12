#!/usr/bin/env bash
# Deploys the API to a throwaway kind cluster behind Envoy Gateway and sends a
# prediction through the gateway. Used by CI; also runs locally with Docker,
# kind, kubectl and helm installed.
set -euo pipefail

IMAGE="${IMAGE:-titanic-prediction:local}"
CLUSTER="${CLUSTER:-titanic}"
ENVOY_GATEWAY_VERSION="${ENVOY_GATEWAY_VERSION:-v1.10.1}"

kind create cluster --name "$CLUSTER" --wait 120s
trap 'kind delete cluster --name "$CLUSTER"' EXIT
kind load docker-image "$IMAGE" --name "$CLUSTER"

echo "--- Installing Envoy Gateway $ENVOY_GATEWAY_VERSION (includes the Gateway API CRDs)"
helm install eg oci://docker.io/envoyproxy/gateway-helm --version "$ENVOY_GATEWAY_VERSION" \
  --namespace envoy-gateway-system --create-namespace --wait --timeout 5m

echo "--- Deploying the API"
kubectl apply -k k8s
kubectl -n titanic set image deployment/titanic-api api="$IMAGE"
kubectl -n titanic rollout status deployment/titanic-api --timeout=180s

echo "--- Exposing it through the gateway"
kubectl apply -k k8s/gateway
kubectl -n titanic wait --for=condition=Programmed gateway/titanic --timeout=180s
ENVOY_SERVICE=$(kubectl -n envoy-gateway-system get service \
  --selector=gateway.envoyproxy.io/owning-gateway-namespace=titanic,gateway.envoyproxy.io/owning-gateway-name=titanic \
  -o jsonpath='{.items[0].metadata.name}')
kubectl -n envoy-gateway-system port-forward "service/$ENVOY_SERVICE" 8080:80 >/dev/null &
PORT_FORWARD=$!
trap 'kill $PORT_FORWARD; kind delete cluster --name "$CLUSTER"' EXIT

for _ in $(seq 1 30); do
  curl -sf localhost:8080/ready && break
  sleep 2
done
echo
curl -sf -X POST localhost:8080/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{"Pclass": 1, "Sex": "female", "Age": 38, "SibSp": 1, "Parch": 0, "Fare": 71.28, "Embarked": "C"}'
echo
kubectl -n titanic get pods -o wide
echo "--- Smoke test passed"
