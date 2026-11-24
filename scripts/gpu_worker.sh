#!/usr/bin/env bash
# A GPU worker: run the commands of a queue file one after the other on one GPU.
#
#   setsid nohup scripts/gpu_worker.sh 0 outputs/cv5/queue.txt >> outputs/cv5/worker0.log 2>&1 &
#
# Each line of the queue is one command, for example "scripts/cv_fold.sh b4_s3407 base 0 --seed 3407".
# The worker takes the first line under a lock, so two workers (one for each GPU) can share one
# queue, and new lines can be added while the workers run. A line "STOP" stops all the workers (it
# stays in the queue). With an empty queue, a worker waits.
set -u
cd "$(dirname "$0")/.." || exit 1
gpu=$1 queue=$2
touch "$queue"
while true; do
  # shellcheck disable=SC2016 # The inner shell expands $1
  job=$(flock "$queue.lock" sh -c 'line=$(head -n 1 "$1"); if [ -n "$line" ] && [ "$line" != STOP ]; then sed -i 1d "$1"; fi; printf "%s" "$line"' sh "$queue")
  if [ "$job" = STOP ]; then
    echo "$(date -Is) GPU $gpu: stop"
    exit 0
  fi
  if [ -z "$job" ]; then
    sleep 60
    continue
  fi
  echo "$(date -Is) GPU $gpu: $job"
  CUDA_VISIBLE_DEVICES=$gpu bash -c "$job" || echo "$(date -Is) GPU $gpu FAILED: $job"
done
