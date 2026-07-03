#!/bin/bash

# 1. Force clear the old fixer pod
kubectl delete pod pvc-fixer --grace-period=0 --force 2>/dev/null

# 2. Spin up the new one
kubectl run pvc-fixer --image=busybox --overrides="$(cat scripts/check-pvc.json)"

# 3. FIX: Securely wait until the pod is actually ready to accept exec commands
echo "Waiting for pvc-fixer pod to be ready..."
kubectl wait --for=condition=Ready pod/pvc-fixer --timeout=60s

# 4. Clear out old nested structures on the PVC
kubectl exec pvc-fixer -- sh -c "rm -rf /mnt/adapters/gliner/*"

# 5. Sync the layouts
for folder in synthetic_adapters/*/; do
  site=$(basename "$folder")
  echo "Syncing $site layout to PVC..."
  
  # Create the target directory structure on the PVC
  kubectl exec pvc-fixer -- mkdir -p /mnt/adapters/gliner/"$site"/model/lora_adapter
  
  # FIX: Cleaned up cp syntax to copy contents smoothly into the pre-made folder
  kubectl cp synthetic_adapters/"$site"/model/lora_adapter/. pvc-fixer:/mnt/adapters/gliner/"$site"/model/lora_adapter/
done

echo "🎉 All adapters successfully synced to PVC!"