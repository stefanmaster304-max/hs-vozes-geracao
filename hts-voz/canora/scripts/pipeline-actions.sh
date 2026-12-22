#!/bin/bash
# Beatriz/Rafael HTS training on GitHub Actions. Same recipe as local pipeline.sh
# (GV OFF via ENGIN=0, beta/gain set at export locally), split in phases with
# checkpoint artifacts between jobs because of the 6h job limit.
# Usage: pipeline-actions.sh <voice> <phase 1|2|3> <train_cap_minutes>
set -u
VOICE=$1; PHASE=$2; CAP=${3:-240}
BASE=/home/hatch/workspace/hts-voz/canora/$VOICE
SCRIPTS=/home/hatch/workspace/hts-voz/canora/scripts
cd $BASE
export RHVOICE_DATA_PATH=/home/hatch/workspace/hts-voz/toolchain/RHVoice/data
export PERL5LIB=$BASE/treino/scripts
VBU=/home/hatch/workspace/hts-voz/toolchain/RHVoice/src/scripts/general/voice-building-utils
PY=/home/hatch/workspace/hts-voz/venv/bin/python
ETAPAS=$BASE/etapas; mkdir -p $ETAPAS
LOG=$BASE/pipeline.log
stage() {
  local name=$1; shift
  if [ -f "$ETAPAS/$name.done" ]; then echo "[$(date -Is)] SKIP $name" | tee -a $LOG; return 0; fi
  echo "[$(date -Is)] START $name" | tee -a $LOG; local t0=$(date +%s)
  if "$@"; then echo "[$(date -Is)] DONE $name $(( $(date +%s) - t0 ))s" | tee -a $LOG; touch "$ETAPAS/$name.done"
  else echo "[$(date -Is)] FAIL $name rc=$?" | tee -a $LOG; exit 1; fi
}
# Files uploaded via the Contents API lose the executable bit (run
# 51113361612 died at configure: PermissionError './configure'). Restore it
# wherever the training tree already exists; configure_fn does it again.
chmod +x $BASE/treino/configure $BASE/treino/config.status \
  $BASE/treino/data/scripts/* 2>/dev/null || true
configure_fn() { chmod +x ./configure ./config.status data/scripts/* 2>/dev/null; \
  echo y | $PY $VBU configure && \
  sed -i 's/^\$ENGIN = 1;/\$ENGIN = 0;/' scripts/Config.pm && \
  grep -n 'useGV\|ENGIN =' scripts/Config.pm; }
scp_fn() { (cd data && make scp list); }
if [ "$PHASE" = "1" ]; then
  stage preparar $PY $SCRIPTS/preparar.py $VOICE
  cd treino
  stage import-recordings $PY $SCRIPTS/importar.py $VOICE
  stage extract-f0 $PY $VBU extract-f0 --cores 4
  stage extract-mgc $PY $VBU extract-mgc --cores 4 --skip True
  stage extract-bap $PY $VBU extract-bap --cores 4 --skip True
  stage segment $PY $VBU segment
  cd ..
  stage alinhar-texto $PY $SCRIPTS/alinhar-texto.py $VOICE
  cd treino
  stage cmp $PY $SCRIPTS/compor-cmp.py $PWD
  stage label $PY $VBU label
  stage make-questions $PY $VBU make-questions
  stage configure configure_fn
  stage scp scp_fn
else
  cd treino
  # Resuming a checkpoint taken before configure (estado-*-3 of run
  # 51113361612): configure/scp must still run before make voice, otherwise
  # the copied piloto Makefile/Config.pm point at piloto/treino paths.
  # stage() skips each one if its .done marker is already present.
  stage configure configure_fn
  stage scp scp_fn
fi
# Training with internal cap so the checkpoint upload always runs.
if [ -f "$ETAPAS/training.done" ]; then
  echo "training already done"
else
  echo "[$(date -Is)] START training cap=${CAP}m phase=$PHASE" | tee -a $LOG
  timeout -k 60s ${CAP}m make voice
  rc=$?
  echo "[$(date -Is)] training rc=$rc" | tee -a $LOG
  if [ $rc -eq 0 ]; then touch "$ETAPAS/training.done";
  elif [ $rc -eq 124 ] || [ $rc -eq 137 ]; then echo "cap reached, checkpoint for next phase";
  else echo "training failed rc=$rc"; tail -50 log 2>/dev/null; exit 1; fi
fi
cd $BASE
if [ -f "$ETAPAS/training.done" ] && [ ! -f "$ETAPAS/exportar.done" ]; then
  cd treino
  stage exportar $PY $VBU export-voice
  cd $BASE
  ls -la voz-exportada/$VOICE/24000/ || ls -laR voz-exportada | head -40
  touch $BASE/DONE
fi
echo "[$(date -Is)] PHASE $PHASE $VOICE END done=$([ -f $BASE/DONE ] && echo yes || echo no)" | tee -a $LOG
