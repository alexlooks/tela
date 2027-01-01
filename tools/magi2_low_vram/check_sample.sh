#!/bin/sh
set -eu
exe=${1:?provide the path to qtip_test}
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
url=https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/779c34e843616c5d485be68ba2c516f01a937bb0/magi2_qtip_2bit.safetensors
sample_range() {
  end=$(($2 + $3 - 1))
  curl -fsSL --retry 2 --retry-all-errors --max-time 45 --max-filesize 8192 -r "$2-$end" \
    -D "$dir/header" "$url?part=${prefix:-}$1" -o "$dir/${dest:-}$1.bin"
  grep -qi "^content-range: bytes $2-$end/137270249600" "$dir/header"
}
sample_range weight 40196108044 8192
sample_range weight_s_channel 38640118696 256
sample_range weight_s_rel 38800190568 512
sample_range weight_codebook_qtip 38640110504 8192
mkdir "$dir/down"
dest=down/
prefix=down_
sample_range weight 39122366062 8192
sample_range weight_s_channel 38631721896 64
sample_range weight_s_rel 38733081704 512
sample_range weight_codebook_qtip 38631713704 8192
"$exe" "$dir"
