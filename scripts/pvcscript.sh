#!/bin/bash

# 1. Force clear the old fixer pod
kubectl delete pod pvc-fixer --grace-period=0 --force 2>/dev/null

# 2. Spin up the fixer pod
kubectl run pvc-fixer --image=busybox --overrides="$(cat scripts/check-pvc.json)"

# 3. Wait until the pod is fully running
echo "Waiting for pvc-fixer pod to be ready..."
kubectl wait --for=condition=Ready pod/pvc-fixer --timeout=60s

# 4. Clean out any mismatched directories on the volume
kubectl exec pvc-fixer -- sh -c "rm -rf /mnt/adapters/*"

# 5. Sync your layouts with the nested gliner folder (Production Match!)
for folder in synthetic_adapters/*/; do
  site=$(basename "$folder")
  echo "Syncing $site layout to PVC under gliner/ folder..."
  
  # Notice the "gliner/" wrapper is back here!
  kubectl exec pvc-fixer -- mkdir -p /mnt/adapters/gliner/"$site"/model/lora_adapter
  kubectl cp synthetic_adapters/"$site"/model/lora_adapter/. pvc-fixer:/mnt/adapters/gliner/"$site"/model/lora_adapter/
done

echo "🎉 PVC successfully populated with production layout!"