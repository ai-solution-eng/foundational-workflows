#!/bin/bash
# configure-oidc-rag.sh — register this deployment's SSO callback in the UA
# realm's `ua` client and print the values block for the RAG chart.
#
# The Open WebUI pattern (frameworks/open-webui/configure_oidc.sh), adapted:
# run ONCE per deployment from a terminal with the cluster KUBECONFIG — it
# adds https://<endpoint>/oauth/oidc/callback to the ua client's valid
# redirect URIs and writes the values block for security.oidc.sso.  The FULL
# client secret is written ONLY to a mode-0600 file (never echoed to stdout or
# stderr); stdout carries the values block with a masked prefix.
#
# Idempotent-ish: it will NOT add a duplicate redirect URI (checks first).
#
# TLS: these calls carry the Keycloak ADMIN password and the shared `ua` client
# secret, so they ALWAYS verify TLS.  A CA bundle is taken from RAG_CA_BUNDLE
# (default ~/.config/opencode/pcai-aie-root-ca.crt) when present; otherwise
# curl verifies against the SYSTEM trust store.  Verification is never
# disabled: a missing explicit RAG_CA_BUNDLE or an untrusted certificate fails
# closed with a clear message.
# The admin password reaches curl on STDIN (--data-binary @-), never in argv --
# argv is world-readable through /proc on a shared jump host.
#
# Requirements: kubectl (kubeconfig for the environment), curl, jq.

set -euo pipefail

REALM="UA"
CLIENT="ua"
# The deployment's VirtualService endpoint — override if you deploy under a
# different hostname.
VIRTUAL_SERVICE_NAME="${VIRTUAL_SERVICE_NAME:-rag-mcp-server}"

command -v jq >/dev/null || { echo "jq is required"; exit 1; }
command -v kubectl >/dev/null || { echo "kubectl is required"; exit 1; }

# --- TLS verification for every call that carries a credential ----------------
# Never -k: an explicit RAG_CA_BUNDLE must exist; otherwise use the platform
# default bundle if present, else curl's system trust store (which fails
# closed on an untrusted certificate).
CA_BUNDLE="${RAG_CA_BUNDLE:-${HOME}/.config/opencode/pcai-aie-root-ca.crt}"
if [ -n "${RAG_CA_BUNDLE:-}" ] && [ ! -f "${RAG_CA_BUNDLE}" ]; then
  echo "ERROR: RAG_CA_BUNDLE='${RAG_CA_BUNDLE}' does not exist -- refusing to call Keycloak without TLS verification." >&2
  exit 1
fi
if [ -n "${CA_BUNDLE}" ] && [ -f "${CA_BUNDLE}" ]; then
  CURL_TLS=(--cacert "${CA_BUNDLE}")
  echo "TLS: verifying with CA bundle ${CA_BUNDLE}"
else
  CURL_TLS=()
  echo "TLS: verifying with the system CA store (set RAG_CA_BUNDLE=<pcai-aie-root-ca.crt> if the platform CA is not trusted)" >&2
fi

DOMAIN_NAME=$(kubectl get cm ezapp-manager-parameters -n ezapp-system -o jsonpath='{..DOMAIN_NAME}')
KEYCLOAK_URL="https://keycloak.${DOMAIN_NAME}"
echo "Keycloak: ${KEYCLOAK_URL}  realm: ${REALM}  client: ${CLIENT}"

# --- admin token (master realm, admin-cli) ------------------------------------
KEYCLOAK_ADMIN_PASSWORD=$(kubectl get secrets admin-pass -n keycloak -o template='{{.data.password | base64decode}}')
# The password is URL-encoded and POSTed on STDIN (--data-binary @-): it must
# never appear in curl's argv, which is world-readable through /proc.
ADMIN_TOKEN=$(printf 'username=admin&password=%s&grant_type=password&client_id=admin-cli' \
    "$(printf '%s' "${KEYCLOAK_ADMIN_PASSWORD}" | jq -sRr @uri)" \
  | curl "${CURL_TLS[@]}" -s -X POST "${KEYCLOAK_URL}/realms/master/protocol/openid-connect/token" \
      -H "Content-Type: application/x-www-form-urlencoded" \
      --data-binary @- | jq -r '.access_token')
[ -n "$ADMIN_TOKEN" ] && [ "$ADMIN_TOKEN" != "null" ] || { echo "FAILED to get an admin token"; exit 1; }

# The token must never appear in curl's argv (world-readable via /proc):
# stage the Authorization header in a 0600 file and pass it via -H @file.
AUTH_HEADER_FILE=$(mktemp)
VALUES_TEMPLATE_FILE=""
cleanup() {
  rm -f "$AUTH_HEADER_FILE"
  [ -n "$VALUES_TEMPLATE_FILE" ] && rm -f "$VALUES_TEMPLATE_FILE"
  return 0
}
trap cleanup EXIT
printf 'Authorization: Bearer %s' "$ADMIN_TOKEN" >"$AUTH_HEADER_FILE"
chmod 600 "$AUTH_HEADER_FILE"

# --- the ua client -------------------------------------------------------------
CLIENT_ID=$(curl "${CURL_TLS[@]}" -s -X GET -H @"${AUTH_HEADER_FILE}" \
                 "${KEYCLOAK_URL}/admin/realms/${REALM}/clients?clientId=${CLIENT}" | jq -r '.[0].id')
[ -n "$CLIENT_ID" ] && [ "$CLIENT_ID" != "null" ] || { echo "client '${CLIENT}' not found in realm ${REALM}"; exit 1; }

CLIENT_SECRET=$(curl "${CURL_TLS[@]}" -s -X GET "${KEYCLOAK_URL}/admin/realms/${REALM}/clients/${CLIENT_ID}" \
                     -H "Content-Type: application/json" -H @"${AUTH_HEADER_FILE}" | jq -r '.secret')
[ -n "$CLIENT_SECRET" ] && [ "$CLIENT_SECRET" != "null" ] || { echo "FAILED to read the client secret for '${CLIENT}'"; exit 1; }

# --- register the callback URL (no duplicates) --------------------------------
OIDC_CALLBACK_URL="https://${VIRTUAL_SERVICE_NAME}.${DOMAIN_NAME}/oauth/oidc/callback"
CURRENT=$(curl "${CURL_TLS[@]}" -s -X GET "${KEYCLOAK_URL}/admin/realms/${REALM}/clients/${CLIENT_ID}" \
    -H "Content-Type: application/json" -H @"${AUTH_HEADER_FILE}")
if echo "$CURRENT" | jq -e --arg u "$OIDC_CALLBACK_URL" '.redirectUris | index($u)' >/dev/null; then
  echo "redirect URI already registered: ${OIDC_CALLBACK_URL}"
else
  REDIRECT_URIS=$(echo "$CURRENT" | jq '.redirectUris' | jq ". += [\"${OIDC_CALLBACK_URL}\"]")
  curl "${CURL_TLS[@]}" -s -o /dev/null -w "redirect-URI registration HTTP %{http_code}\n" -X PUT \
    "${KEYCLOAK_URL}/admin/realms/${REALM}/clients/${CLIENT_ID}" \
    -H "Content-Type: application/json" \
    -H @"${AUTH_HEADER_FILE}" \
    -d "{
          \"clientId\": \"${CLIENT}\",
          \"name\": \"${CLIENT}\",
          \"redirectUris\": ${REDIRECT_URIS}
  }"
fi

# --- what to put in the values -------------------------------------------------
# The full client secret is KEY MATERIAL: it goes ONLY to a mode-0600 file and
# is NEVER printed.  A quoted heredoc means nothing in it is executed or
# expanded; the non-secret placeholders are filled in with sed afterwards.
VALUES_TEMPLATE_FILE=$(mktemp "${TMPDIR:-/tmp}/oidc-rag-template.XXXXXX")
chmod 600 "$VALUES_TEMPLATE_FILE"
cat >"$VALUES_TEMPLATE_FILE" <<'VALUES'

# --- paste into your values (security.oidc.sso) --------------------------------
security:
  oidc:
    enabled: true
    issuer: "__KEYCLOAK_URL__/realms/__REALM__"
    audience: ua
    identityClaim: preferred_username
    jwksUrl: "http://keycloak-headless.keycloak.svc.cluster.local:8080/realms/__REALM__/protocol/openid-connect/certs"
    sso:
      enabled: true
      clientId: "__CLIENT__"
      clientExistingSecret: "oidc-client"    # kubectl -n <ns> create secret generic oidc-client --from-literal=clientSecret='<below>'
      redirectUri: "__OIDC_CALLBACK_URL__"
      providerUrl: "http://keycloak-headless.keycloak.svc.cluster.local:8080/realms/__REALM__/.well-known/openid-configuration"
      scopes: "openid profile email"
      cookieSecure: true

# Client secret (KEY MATERIAL — put it in the Secret named above):
#   __SECRET_PREFIX__…  (the full value is in the mode-0600 file, NEVER printed)
VALUES
SECRET_PREFIX="${CLIENT_SECRET:0:4}"
sed -i \
  -e "s|__KEYCLOAK_URL__|${KEYCLOAK_URL}|g" \
  -e "s|__REALM__|${REALM}|g" \
  -e "s|__CLIENT__|${CLIENT}|g" \
  -e "s|__OIDC_CALLBACK_URL__|${OIDC_CALLBACK_URL}|g" \
  -e "s|__SECRET_PREFIX__|${SECRET_PREFIX}|g" \
  "$VALUES_TEMPLATE_FILE"
# stdout gets the values block (no secret).
cat "$VALUES_TEMPLATE_FILE"
# The secret lives only in the 0600 file (kept for the operator to copy).
VALUES_FILE=$(mktemp "${TMPDIR:-/tmp}/oidc-rag-values.XXXXXX")
chmod 600 "$VALUES_FILE"
{
  cat "$VALUES_TEMPLATE_FILE"
  printf '\n# Full client secret (KEY MATERIAL — copy into the Secret, then delete this file):\n'
  printf '%s\n' "${CLIENT_SECRET}"
} >"$VALUES_FILE"
echo "NOTE: the ua client secret is shared by every OIDC app on this environment — handle it like the platform credential it is." >&2
echo "The full client secret (prefix ${SECRET_PREFIX}…) was NOT printed; the complete values block was written to ${VALUES_FILE} (mode 0600). Copy it into the Secret, then delete the file." >&2
