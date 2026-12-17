#!/bin/bash
# Create the GPU server on Google Cloud. GPUs are often sold out in a zone,
# so we simply try every zone that has the GPU until one works.
# Run it in Cloud Shell (gcloud is already installed and logged in there):
#   bash create_gpu_vm.sh

NAME=plotsearch-gpu

# newest "Deep Learning VM" image (Ubuntu 22.04 + CUDA + NVIDIA driver)
FAMILY=$(gcloud compute images list --project=deeplearning-platform-release --no-standard-images \
  --filter="family~^common-cu12.*ubuntu-2204" --sort-by=~creationTimestamp --limit=1 \
  --format="value(family)")
echo "image family: $FAMILY"

try_gpu() {
  GPU=$1        # e.g. nvidia-tesla-t4
  MACHINE=$2    # e.g. n1-standard-4
  # zones that have this GPU, US first, then Canada, then Europe
  for PREFIX in us northamerica europe; do
    for ZONE in $(gcloud compute accelerator-types list --filter="name~^$GPU\$" \
                  --format="value(zone.basename())" | grep "^$PREFIX" | sort); do
      echo "===== trying $GPU in $ZONE"
      if gcloud compute instances create $NAME --zone=$ZONE \
          --machine-type=$MACHINE --accelerator=type=$GPU,count=1 \
          --maintenance-policy=TERMINATE \
          --image-project=deeplearning-platform-release --image-family=$FAMILY \
          --boot-disk-size=100GB --boot-disk-type=pd-balanced \
          --metadata=install-nvidia-driver=True \
          --tags=http-server,plotsearch; then
        echo "SUCCESS: created $NAME in $ZONE with $GPU"
        exit 0
      fi
    done
  done
}

try_gpu nvidia-tesla-t4 n1-standard-4   # about $0.45 / hour
try_gpu nvidia-l4 g2-standard-4         # about $0.75 / hour
echo "No zone had a free GPU right now. Try again later."
