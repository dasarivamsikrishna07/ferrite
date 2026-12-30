#!/bin/bash
# usage: wait.sh ember-pilot|ember-pilot-eval <outdir> [file-pattern]
#   wait for the kernel to finish, download its outputs, print SUMMARY.log
K=/c/Users/dasari/audit/kaggle/pilot
KG=/c/Users/dasari/.local/bin/kaggle.exe
set -a; . <(grep -E '^(KAGGLE_API_TOKEN|KAGGLE_USERNAME)=' /c/Users/dasari/Documents/Programs/ai-projects/.env | sed 's/\r$//'); set +a
export KAGGLE_USERNAME=vamsikrishna00007
cd "$K"
for i in $(seq 1 400); do
  s=$($KG kernels status vamsikrishna00007/$1 2>&1)
  case "$s" in *COMPLETE*|*ERROR*|*CANCEL*) break;; esac; sleep 30
done
echo "$s"
rm -rf "$2"; mkdir -p "$2"
if [ -n "$3" ]; then
  $KG kernels output vamsikrishna00007/$1 -p "$2" -q --file-pattern "$3" >/dev/null 2>&1
else
  $KG kernels output vamsikrishna00007/$1 -p "$2" -q >/dev/null 2>&1
fi
cat "$2/SUMMARY.log"
