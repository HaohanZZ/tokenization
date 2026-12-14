#!/bin/bash
# 每 5 分钟把每个变体的 metrics/probe/intervene 以「变体名_文件名」快照到网盘，
# 避免 cp runs/*/metrics.json 同名覆盖导致丢数据。
while true; do
  mkdir -p /mnt/fmf_results
  for d in /root/fmf/runs/*/; do
    [ -d "$d" ] || continue
    v=$(basename "$d")
    for f in metrics.json probe.json intervene.json; do
      [ -f "$d$f" ] && cp "$d$f" "/mnt/fmf_results/${v}_${f}" 2>/dev/null
    done
  done
  for f in swap_c.json summary.md; do
    [ -f "/root/fmf/runs/$f" ] && cp "/root/fmf/runs/$f" "/mnt/fmf_results/$f" 2>/dev/null
  done
  cp /root/fmf/gate.log /root/fmf/resume.log /mnt/fmf_results/ 2>/dev/null
  cp /root/fmf/build_extra.log /mnt/fmf_results/ 2>/dev/null
  sleep 60
done
