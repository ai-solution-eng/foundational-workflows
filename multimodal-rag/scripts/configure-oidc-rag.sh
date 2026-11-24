#!/bin/bash
# configure-oidc-rag.sh — register this deployment's SSO callback in the UA
# realm's `ua` client and print the values block for the RAG chart.
#
# The Open WebUI pattern (frameworks/open-webui/configure_oidc.sh), adapted:
# run ONCE per deployment from a terminal with the cluster KUBECONFIG — it
# adds https://<endpoint>/oauth/oidc/callback to the ua client's valid
# redirect URIs and prints the client secret for security.oidc.sso.
#
# Idempotent-ish: it will NOT add a duplicate redirect URI (checks first).
#
# TLS: these calls carry the Keycloak ADMIN password and the shared `ua` client
# secret, so they verify the platform CA when one is available (RAG_CA_BUNDLE,
# default ~/.config/opencode/pcai-aie-root-ca.crt).  Only when no bundle is
# found does it fall back to `curl -k`, with a loud warning.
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
CA_BUNDLE="${RAG_CA_BUNDLE:-${HOME}/.config/opencode/pcai-aie-root-ca.crt}"
if [ -n "${CA_BUNDLE}" ] && [ -f "${CA_BUNDLE}" ]; then
  CURL_TLS=(--cacert "${CA_BUNDLE}")
  echo "TLS: verifying with CA bundle ${CA_BUNDLE}"
else
  CURL_TLS=(-k)
  echo "WARNING: no CA bundle at '${CA_BUNDLE}' -- TLS verification is DISABLED" >&2
  echo "         (-k) on the calls carrying the Keycloak admin password and the" >&2
  echo "         shared ua client secret.  Set RAG_CA_BUNDLE=<pcai-aie-root-ca.crt>." >&2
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
trap 'rm -f "$AUTH_HEADER_FILE"' EXIT
printf 'Authorization: Bearer %s' "$ADMIN_TOKEN" >"$AUTH_HEADER_FILE"
chmod 600 "$AUTH_HEADER_FILE"

# --- the ua client -------------------------------------------------------------
CLIENT_ID=$(curl "${CURL_TLS[@]}" -s -X GET -H @"${AUTH_HEADER_FILE}" \
                 "${KEYCLOAK_URL}/admin/realms/${REALM}/clients?clientId=${CLIENT}" | jq -r '.[0].id')
[ -n "$CLIENT_ID" ] && [ "$CLIENT_ID" != "null" ] || { echo "client '${CLIENT}' not found in realm ${REALM}"; exit 1; }

CLIENT_SECRET=$(curl "${CURL_TLS[@]}" -s -X GET "${KEYCLOAK_URL}/admin/realms/${REALM}/clients/${CLIENT_ID}" \
                     -H "Content-Type: application/json" -H @"${AUTH_HEADER_FILE}" | jq -r '.secret')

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
cat <<VALUES

# --- paste into your values (security.oidc.sso) --------------------------------
security:
  oidc:
    enabled: true
    issuer: "${KEYCLOAK_URL}/realms/${REALM}"
    audience: ua
    identityClaim: preferred_username
    jwksUrl: "http://keycloak-headless.keycloak.svc.cluster.local:8080/realms/${REALM}/protocol/openid-connect/certs"
    sso:
      enabled: true
      clientId: "${CLIENT}"
      clientExistingSecret: "oidc-client"    # kubectl -n <ns> create secret generic oidc-client --from-literal=clientSecret='<below>'
      redirectUri: "${OIDC_CALLBACK_URL}"
      providerUrl: "http://keycloak-headless.keycloak.svc.cluster.local:8080/realms/${REALM}/.well-known/openid-configuration"
      scopes: "openid profile email"
      cookieSecure: true

# Client secret (KEY MATERIAL — put it in the Secret named above):
#   $(echo "$CLIENT_SECRET" | sed 's/\(....\).*/\1…/')  <full value printed ONLY here>
${CLIENT_SECRET}
VALUES
echo "NOTE: the ua client secret is shared by every OIDC app on this environment — handle it like the platform credential it is."
