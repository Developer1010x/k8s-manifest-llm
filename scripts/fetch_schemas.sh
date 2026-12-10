#!/usr/bin/env bash
# Vendor the strict, standalone JSON schemas kubeconform needs, so validation runs offline and
# is pinned to one Kubernetes version. Source: https://github.com/yannh/kubernetes-json-schema
set -euo pipefail
K8S_VERSION="${K8S_VERSION:-v1.33.0}"
DEST="$(cd "$(dirname "$0")/.." && pwd)/schemas/${K8S_VERSION}-standalone-strict"
BASE="https://raw.githubusercontent.com/yannh/kubernetes-json-schema/master/${K8S_VERSION}-standalone-strict"
mkdir -p "$DEST"
for f in deployment-apps-v1 service-v1 configmap-v1 secret-v1 ingress-networking-v1 \
         horizontalpodautoscaler-autoscaling-v2 cronjob-batch-v1 statefulset-apps-v1 \
         persistentvolumeclaim-v1 networkpolicy-networking-v1 \
         namespace-v1 pod-v1 job-batch-v1 serviceaccount-v1; do
  [ -s "$DEST/$f.json" ] && continue
  curl -fsSL --retry 3 -o "$DEST/$f.json" "$BASE/$f.json"
  echo "fetched $f.json"
done
