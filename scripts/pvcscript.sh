kubectl delete pod pvc-fixer --grace-period=0 --force 2>/dev/null
kubectl run pvc-fixer --image=busybox --overrides="$(cat scripts/check-pvc.json)"

# Wait 5 seconds to let the pod transition to 'Running'
sleep 5

kubectl exec pvc-fixer -- sh -c "rm -rf /mnt/adapters/gliner/*"

for folder in synthetic_adapters/*/; do \
  site=$(basename "$folder"); \
  echo "Syncing $site layout to PVC..."; \
  kubectl exec pvc-fixer -- mkdir -p /mnt/adapters/gliner/"$site"/model/lora_adapter; \
  kubectl cp synthetic_adapters/"$site"/model/lora_adapter/. pvc-fixer:/mnt/adapters/gliner/"$site"/model/lora_adapter/; \
done