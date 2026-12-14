#!/bin/bash
# 阶段 1 补跑 + v1.0 链（2026-12-13 修复 pq/random 崩溃后的恢复脚本）
# 用法：nohup bash resume.sh > resume.log 2>&1 &
cd /root/fmf
set -E
set -o pipefail

persist_small() {
  mkdir -p /mnt/fmf_results/data
  # 每个变体按「变体_文件」命名，避免同名覆盖
  for d in runs/*/; do
    [ -d "$d" ] || continue
    v=$(basename "$d")
    for f in metrics.json probe.json intervene.json; do
      [ -f "$d$f" ] && cp "$d$f" "/mnt/fmf_results/${v}_${f}" 2>/dev/null || true
    done
  done
  cp runs/swap_c.json runs/summary.md /mnt/fmf_results/ 2>/dev/null || true
  cp runs/*.log /mnt/fmf_results/ 2>/dev/null || true
  cp build_extra.log gate.log /mnt/fmf_results/ 2>/dev/null || true
  cp probe_morph.py probe_intervene.py probe_semantic.py summarize_results.py build_extra_maps.py train.py gate.py /mnt/fmf_results/ 2>/dev/null || true
  cp -r model/. /mnt/fmf_results/model/ 2>/dev/null || true
  cp -r tokenizers/. /mnt/fmf_results/tokenizers/ 2>/dev/null || true
  cp data/fmf/bpe.json data/fmf/meta.json /mnt/fmf_results/data/ 2>/dev/null || true
  cp data/fmf/maps_*.pt /mnt/fmf_results/data/ 2>/dev/null || true
}

release_now() {
  echo "release_now: 设 1 分钟定时释放（1500 分钟定时器兜底）"
  /public/script/tsd --is_save n --snap_name no_save --timed 1 --nohup y 2>/dev/null || true
}

stop_loss() {
  mkdir -p /mnt/fmf_results
  echo "STOP_LOSS: $1" | tee -a /mnt/fmf_results/STOP_LOSS.txt
  persist_small
  release_now
  echo STOP_LOSS_DONE
  exit 0
}

trap 'stop_loss "command error at line $LINENO"' ERR
set -e

for v in pq random; do
  python train.py --variant $v --data data/fmf --tokens 500000000 --batch 16 --seq 512 --seed 0 --out runs/${v}_s0 2>&1 | tee runs/${v}_s0.log
done

for v in bpe tree pq random; do
  python probe_morph.py --data data/fmf --text data/en-1.9gb.txt --ckpt runs/${v}_s0 --variant $v --out runs/${v}_s0/probe.json
done
python summarize_results.py --runs runs --out runs/summary.md

set +e
python gate.py > gate.log 2>&1
gate_rc=$?
set -e
cat gate.log
if [ $gate_rc -ne 0 ]; then stop_loss "H1/H4 fail"; fi

python build_extra_maps.py --data data/fmf --text data/en-1.9gb.txt --out data/fmf 2>&1 | tee build_extra.log
for v in semantic semantic_random mul; do
  python train.py --variant $v --data data/fmf --tokens 500000000 --batch 16 --seq 512 --seed 0 --out runs/${v}_s0 2>&1 | tee runs/${v}_s0.log
done
python probe_semantic.py --data data/fmf --ckpt-sem runs/semantic_s0 --ckpt-rand runs/semantic_random_s0 --out runs/swap_c.json 2>&1 | tee runs/swap_c.log
python probe_intervene.py --data data/fmf --ckpt runs/semantic_s0 --variant semantic --out runs/semantic_s0/intervene.json 2>&1 | tee runs/semantic_intervene.log

persist_small
echo RESUME_DONE
