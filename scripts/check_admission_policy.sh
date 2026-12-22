#!/usr/bin/env bash
# Check the chart's admission policy against a real API server.
#
# Starts etcd and kube-apiserver -- no scheduler, controller-manager or kubelet:
# admission runs in the API server alone -- installs the policy as rendered,
# and checks that each request it should refuse is refused and each it should
# let through is let through: as an ordinary user, as the controller's
# ServiceAccount, and in an exempt namespace.  The policy's expressions are
# compiled and type-checked by the API server itself, which is the point: a
# CEL mistake either refuses every pod or none, and nothing short of a real
# API server shows which.
#
# Usage: [EXEMPT_GROUP=group] scripts/check_admission_policy.sh BIN_DIR POLICY_YAML CONTROLLER_USER
#   BIN_DIR          holds etcd, kube-apiserver and kubectl
#   POLICY_YAML      the rendered policy and binding, with Deny; e.g.
#                      helm template gpu-reservation-controller \
#                        helm/gpu-reservation-controller --namespace gpu-res \
#                        --set reservationApiUrl=https://gpures.example.edu \
#                        --set admissionPolicy.enabled=true \
#                        --set 'admissionPolicy.validationActions={Deny}' \
#                        --show-only templates/admission-policy.yaml
#   CONTROLLER_USER  the controller's ServiceAccount username, e.g.
#                      system:serviceaccount:gpu-res:gpu-reservation-controller
#   EXEMPT_GROUP     optional: a group the policy was rendered to exempt
#                      (admissionPolicy.exemptGroups), to check that path too
set -euo pipefail

BIN=$(cd "$1" && pwd)
POLICY=$2
CONTROLLER=$3
for tool in etcd kube-apiserver kubectl; do
  [ -x "$BIN/$tool" ] || { echo "missing $BIN/$tool"; exit 2; }
done
WORK=$(mktemp -d)
ETCD_PORT=${ETCD_PORT:-12379}
API_PORT=${API_PORT:-16443}
PIDS=()

cleanup() {
  for pid in "${PIDS[@]:-}"; do
    [ -n "$pid" ] && kill "$pid" 2>/dev/null || true
  done
  wait 2>/dev/null || true
  rm -rf "$WORK"
}
trap cleanup EXIT

"$BIN/etcd" --data-dir "$WORK/etcd" \
  --listen-client-urls "http://127.0.0.1:${ETCD_PORT}" \
  --advertise-client-urls "http://127.0.0.1:${ETCD_PORT}" \
  --listen-peer-urls "http://127.0.0.1:$((ETCD_PORT + 1))" \
  --log-level error > "$WORK/etcd.log" 2>&1 &
PIDS+=($!)
for _ in $(seq 1 30); do
  curl -sf "http://127.0.0.1:${ETCD_PORT}/health" > /dev/null 2>&1 && break
  sleep 1
done
if ! curl -sf "http://127.0.0.1:${ETCD_PORT}/health" > /dev/null 2>&1; then
  echo "etcd did not become healthy"
  tail -20 "$WORK/etcd.log"
  exit 1
fi

openssl genrsa -out "$WORK/sa.key" 2048 2>/dev/null
openssl rsa -in "$WORK/sa.key" -pubout -out "$WORK/sa.pub" 2>/dev/null
echo "admin-token,admin,admin-uid,system:masters" > "$WORK/tokens.csv"

# The ServiceAccount admission plugin would refuse every pod: nothing here
# creates the namespace's default ServiceAccount.
"$BIN/kube-apiserver" \
  --etcd-servers="http://127.0.0.1:${ETCD_PORT}" \
  --cert-dir="$WORK/certs" --secure-port="${API_PORT}" \
  --bind-address=127.0.0.1 --advertise-address=127.0.0.1 \
  --service-account-issuer=https://kubernetes.default.svc \
  --service-account-key-file="$WORK/sa.pub" \
  --service-account-signing-key-file="$WORK/sa.key" \
  --token-auth-file="$WORK/tokens.csv" \
  --authorization-mode=AlwaysAllow \
  --service-cluster-ip-range=10.0.0.0/24 \
  --disable-admission-plugins=ServiceAccount \
  > "$WORK/apiserver.log" 2>&1 &
PIDS+=($!)

kc() {
  "$BIN/kubectl" --server="https://127.0.0.1:${API_PORT}" \
    --insecure-skip-tls-verify --token=admin-token "$@"
}

for _ in $(seq 1 90); do
  kc get --raw /readyz > /dev/null 2>&1 && break
  sleep 1
done
if ! kc get --raw /readyz > /dev/null 2>&1; then
  echo "kube-apiserver did not become ready"
  tail -40 "$WORK/apiserver.log"
  exit 1
fi

kc create namespace alice > /dev/null
kc create namespace gpu-res > /dev/null
kc apply -f "$POLICY" > /dev/null

pod() {  # pod NAME [EXTRA_METADATA_YAML] [EXTRA_SPEC_YAML]
  cat <<EOF
apiVersion: v1
kind: Pod
metadata:
  name: $1
  labels: {gpu-class: h100}
${2:-}
spec:
  containers: [{name: c, image: registry.k8s.io/pause:3.10}]
${3:-}
EOF
}

RESERVED_TOL='  tolerations: [{key: gpu-class-reservation, operator: Equal, value: h100, effect: NoSchedule}]'

# Wait for the policy to take effect: until then everything is admitted.
for _ in $(seq 1 60); do
  if ! pod probe "" "$RESERVED_TOL" \
      | kc --as=alice -n alice create --dry-run=server -f - > /dev/null 2>&1; then
    break
  fi
  sleep 1
done

warnings=$(kc get validatingadmissionpolicy -o jsonpath='{range .items[*]}{.status.typeChecking.expressionWarnings}{end}')
if [ -n "$warnings" ]; then
  echo "type-check warnings: $warnings"
  exit 1
fi

FAILED=0
PASSED=0
expect() {  # expect allow|deny DESCRIPTION -- COMMAND...
  local want=$1 what=$2
  shift 3
  local out rc=0
  out=$("$@" 2>&1) || rc=$?
  if [ "$want" = allow ] && [ $rc -eq 0 ]; then
    PASSED=$((PASSED + 1)); echo "ok    allow  $what"
  elif [ "$want" = deny ] && [ $rc -ne 0 ] && grep -q "ValidatingAdmissionPolicy" <<<"$out"; then
    PASSED=$((PASSED + 1)); echo "ok    deny   $what"
  else
    FAILED=$((FAILED + 1)); echo "FAIL  $want  $what"; sed 's/^/        /' <<<"$out"
  fi
}

as_alice_create() {  # as_alice_create NAMESPACE  (manifest on stdin)
  kc --as=alice -n "$1" create -f -
}

expect allow "user creates a plain pod with the job-input annotations" -- \
  as_alice_create alice < <(pod p-plain '  annotations: {galends/minimum-runtime-seconds: "3600", galends/usage-group: cse151b, galends/runtime-guarantee: none}')
expect deny  "user creates a pod with the reservation toleration" -- \
  as_alice_create alice < <(pod p-tol "" "$RESERVED_TOL")
expect deny  "user creates a pod tolerating every taint" -- \
  as_alice_create alice < <(pod p-all "" '  tolerations: [{operator: Exists}]')
expect allow "user creates a pod with some other toleration" -- \
  as_alice_create alice < <(pod p-other "" '  tolerations: [{key: nvidia.com/gpu, operator: Exists, effect: NoSchedule}]')
expect deny  "user creates a pod naming a reservation" -- \
  as_alice_create alice < <(pod p-ref '  annotations: {galends/booking-reference: res-42}')
expect deny  "user creates a pod with a termination warning" -- \
  as_alice_create alice < <(pod p-warn '  annotations: {galends/termination-warning-at: "2099-01-01T00:00:00Z"}')
expect deny  "user creates a pod bound to a node" -- \
  as_alice_create alice < <(pod p-node "" '  nodeName: gpu-node-1')
expect allow "user creates a pod tolerating every taint in an exempt namespace" -- \
  as_alice_create kube-system < <(pod p-sys "" '  tolerations: [{operator: Exists}]')
expect allow "user creates a pod naming a reservation in the release namespace" -- \
  as_alice_create gpu-res < <(pod p-rel '  annotations: {galends/booking-reference: res-42}')

# The controller admits p-plain: the toleration and its record, in two patches
# as apply_toleration and annotate_runtime_guarantee make them.
expect allow "controller adds the toleration and its booking reference" -- \
  kc --as="$CONTROLLER" -n alice patch pod p-plain --type=json -p \
  '[{"op":"add","path":"/spec/tolerations/-","value":{"key":"gpu-class-reservation","operator":"Equal","value":"h100","effect":"NoSchedule"}},{"op":"add","path":"/metadata/annotations/galends~1booking-reference","value":"res-7"}]'
expect allow "controller writes its guarantee annotations" -- \
  kc --as="$CONTROLLER" -n alice annotate pod p-plain \
  galends/guaranteed-until=2026-12-21T00:00:00Z galends/guarantee-status=guaranteed
expect allow "user edits an annotation of their own on an admitted pod" -- \
  kc --as=alice -n alice annotate pod p-plain example.edu/note=hello
expect allow "user edits a job-input annotation" -- \
  kc --as=alice -n alice annotate --overwrite pod p-plain galends/minimum-runtime-seconds=7200
expect deny  "user changes the booking reference" -- \
  kc --as=alice -n alice annotate --overwrite pod p-plain galends/booking-reference=res-99
expect deny  "user removes the booking reference" -- \
  kc --as=alice -n alice annotate pod p-plain galends/booking-reference-
expect deny  "user adds a termination warning to an admitted pod" -- \
  kc --as=alice -n alice annotate pod p-plain galends/termination-warning-at=2099-01-01T00:00:00Z
expect deny  "user changes the guarantee status" -- \
  kc --as=alice -n alice annotate --overwrite pod p-plain galends/guarantee-status=overstay
expect deny  "user adds the reservation toleration to a pending pod" -- \
  kc --as=alice -n alice patch pod p-other --type=json -p \
  '[{"op":"add","path":"/spec/tolerations/-","value":{"key":"gpu-class-reservation","operator":"Equal","value":"h100","effect":"NoSchedule"}}]'
expect deny  "user adds a toleration of every taint to a pending pod" -- \
  kc --as=alice -n alice patch pod p-other --type=json -p \
  '[{"op":"add","path":"/spec/tolerations/-","value":{"operator":"Exists"}}]'
expect allow "user adds some other toleration to a pending pod" -- \
  kc --as=alice -n alice patch pod p-other --type=json -p \
  '[{"op":"add","path":"/spec/tolerations/-","value":{"key":"example.edu/maintenance","operator":"Exists","effect":"NoSchedule"}}]'
expect allow "user deletes their admitted pod" -- \
  kc --as=alice -n alice delete pod p-plain --wait=false

# Rendered with admissionPolicy.exemptGroups naming EXEMPT_GROUP.
if [ -n "${EXEMPT_GROUP:-}" ]; then
  expect allow "a member of an exempt group creates a pod with the reservation toleration" -- \
    kc --as=bob --as-group="$EXEMPT_GROUP" -n alice create -f - < <(pod p-admin "" "$RESERVED_TOL")
  expect deny  "a member of another group cannot" -- \
    kc --as=bob --as-group=not-exempt -n alice create -f - < <(pod p-admin2 "" "$RESERVED_TOL")
fi

echo "${PASSED} passed, ${FAILED} failed"
if [ "$FAILED" -ne 0 ]; then
  echo "--- kube-apiserver log (tail) ---"
  tail -20 "$WORK/apiserver.log"
  exit 1
fi
