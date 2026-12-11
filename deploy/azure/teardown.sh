#!/usr/bin/env bash
# Delete everything deploy.sh created (the whole resource group), so nothing keeps billing.
set -euo pipefail
RG="${RG:-revoprint-rg}"
echo "Deleting resource group $RG and everything in it..."
az group delete --name "$RG" --yes --no-wait
echo "Started. It finishes in the background in a few minutes."
