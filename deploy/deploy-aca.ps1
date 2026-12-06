$IMAGE = "ghcr.io/mayenmein/cocoa-pod-ui:v1"
$RG = "rg-cocoa-pod-ui"
$LOC = "southafricanorth"
$ENV_NAME = "env-cocoa-pod-ui"
$APP_NAME = "cocoa-pod-ui"

az containerapp up `
  --name $APP_NAME `
  --resource-group $RG `
  --environment $ENV_NAME `
  --location $LOC `
  --image $IMAGE `
  --ingress external `
  --target-port 8501

az containerapp update `
  --name $APP_NAME `
  --resource-group $RG `
  --min-replicas 0 `
  --max-replicas 1

$FQDN = az containerapp show `
  --name $APP_NAME `
  --resource-group $RG `
  --query properties.configuration.ingress.fqdn `
  -o tsv

Write-Output "Deployed URL: https://$FQDN"