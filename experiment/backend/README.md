# Training backend

Use two clean checkouts of [VL-Calibration](https://github.com/Mr-Loevan/VL-Calibration/tree/d38e15869d3a95d5d0c8fa1627d9745e490685d6).
The patches are independent. Apply each once to the same upstream revision.
The commands below start at the DualRead repository root.

```bash
root="$PWD"
rev=d38e15869d3a95d5d0c8fa1627d9745e490685d6
export VLCAL_FORK="$root/experiment/third_party/vlcal_protocolv2"
export VLCAL_FORK_MEDGEMMA="$root/experiment/third_party/vlcal_medgemma"
(
    set -eu
    for backbone in qwen medgemma
    do
        dst="$VLCAL_FORK"
        if [ "$backbone" = medgemma ]; then dst="$VLCAL_FORK_MEDGEMMA"; fi
        git clone https://github.com/Mr-Loevan/VL-Calibration.git "$dst"
        git -C "$dst" checkout --detach "$rev"
        git -C "$dst" apply --check "$root/experiment/backend/$backbone.patch"
        git -C "$dst" apply "$root/experiment/backend/$backbone.patch"
    done
)
```

The DualRead authors modified data loading, reward handling, training,
rollout, sharding and model support in the upstream verl fork.
Each patch also repairs `verl/trainer/core_algos.py`. The launchers
add both the selected checkout and `experiment/` to the Python path.
Qwen uses 11 modified files and MedGemma uses 13. See the changes
with `git -C "$VLCAL_FORK" diff --stat` or the equivalent command
for MedGemma. Keep the upstream [Apache 2.0 license](LICENSE)
and copyright notices with derived distributions.

Continue with [environment setup](../../docs/setup.md#2-install) and
[the training guide](../../docs/training.md). Inference from exported
checkpoints does not require this backend.
