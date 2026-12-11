#!/usr/bin/env bash
# Deploy RevoPrint to Azure Container Apps from the image GitHub Actions publishes.
#
#   az login
#   bash deploy/azure/deploy.sh
#
# Run it again after a new image is published to roll out the update.
# Optional settings (environment variables):
#   LOCATION   Azure region                  (default: centralindia)
#   RG         resource group name           (default: revoprint-rg)
#   IMAGE      image to run                  (default: ghcr.io/darsh-xye/revoprint-api:latest)
#   ADMIN_KEY  turns on /v1/admin and /metrics; stored as a Container Apps secret, never printed
#   DEMO       1 = Breach Lab and database view on the page (default: 1)
set -euo pipefail

LOCATION="${LOCATION:-centralindia}"
RG="${RG:-revoprint-rg}"
ENV_NAME="${ENV_NAME:-revoprint-env}"
APP="${APP:-revoprint}"
IMAGE="${IMAGE:-ghcr.io/darsh-xye/revoprint-api:latest}"
DEMO="${DEMO:-1}"

command -v az >/dev/null || { echo "Azure CLI not found: https://learn.microsoft.com/cli/azure/install-azure-cli"; exit 1; }
az account show >/dev/null 2>&1 || { echo "Run 'az login' first."; exit 1; }

echo "==> Subscription: $(az account show --query name -o tsv)"
echo "==> Preparing the Container Apps CLI extension and resource providers (first run takes a minute)"
az extension add --name containerapp --upgrade --only-show-errors >/dev/null
az provider register --namespace Microsoft.App --wait --only-show-errors
az provider register --namespace Microsoft.OperationalInsights --wait --only-show-errors

echo "==> Resource group $RG in $LOCATION"
az group create --name "$RG" --location "$LOCATION" --only-show-errors -o none

if ! az containerapp env show --name "$ENV_NAME" --resource-group "$RG" -o none 2>/dev/null; then
  echo "==> Creating Container Apps environment $ENV_NAME (a few minutes)"
  az containerapp env create --name "$ENV_NAME" --resource-group "$RG" --location "$LOCATION" --only-show-errors -o none
fi

ENV_VARS=(REVOPRINT_DEMO="$DEMO" FORWARDED_ALLOW_IPS="*" REVOPRINT_RATE_LIMIT=60)
SECRET_ARGS=()
if [ -n "${ADMIN_KEY:-}" ]; then
  SECRET_ARGS=(--secrets "admin-key=$ADMIN_KEY")
  ENV_VARS+=(REVOPRINT_ADMIN_KEY=secretref:admin-key)
fi

if az containerapp show --name "$APP" --resource-group "$RG" -o none 2>/dev/null; then
  echo "==> Updating $APP to $IMAGE"
  if [ ${#SECRET_ARGS[@]} -gt 0 ]; then
    az containerapp secret set --name "$APP" --resource-group "$RG" "${SECRET_ARGS[@]}" -o none
  fi
  az containerapp update --name "$APP" --resource-group "$RG" --image "$IMAGE" \
    --set-env-vars "${ENV_VARS[@]}" --only-show-errors -o none
else
  echo "==> Creating $APP from $IMAGE"
  az containerapp create --name "$APP" --resource-group "$RG" --environment "$ENV_NAME" \
    --image "$IMAGE" --target-port 8000 --ingress external \
    --cpu 1.0 --memory 2.0Gi --min-replicas 0 --max-replicas 1 \
    ${SECRET_ARGS[@]+"${SECRET_ARGS[@]}"} --env-vars "${ENV_VARS[@]}" --only-show-errors -o none
fi

URL="https://$(az containerapp show --name "$APP" --resource-group "$RG" --query properties.configuration.ingress.fqdn -o tsv)"
echo
echo "Live at: $URL"
echo "API docs: $URL/docs"
echo "It scales to zero when idle, so the first visit after a quiet spell takes ~30-60 s to wake up."
echo "Delete everything with: bash deploy/azure/teardown.sh"
