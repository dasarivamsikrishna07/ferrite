#!/bin/bash
# usage: [CREATE=1] push.sh train|eval [commit message]
#   commit the ember-pilot worktree (if dirty), rebuild the source archives (branch ember-pilot +
#   eval/ from branch ember-eval), publish a new version of the private dataset ember-pilot-src,
#   then push the private kernel: ember-pilot (T4) for "train", ember-pilot-eval (CPU) for "eval".
set -e
R=/c/Users/dasari/Documents/Programs/ai-projects/ferrite-pilot
K=/c/Users/dasari/audit/kaggle/pilot
KG=/c/Users/dasari/.local/bin/kaggle.exe
cd "$R"
if [ -n "$(git status --porcelain)" ]; then
  git add -A ember docs/ember
  git -c user.name=dasarivamsikrishna07 -c user.email=dasarivamsikrishna449@gmail.com commit -q -m "${2:-ember pilot: kaggle scripts}"
fi
mkdir -p "$K/src"; rm -f "$K/src/"*.tar.gz "$K/run_train" "$K/run_eval"
git archive --format=tar.gz --prefix=ferrite/ -o "$K/src/ferrite-src.targz" HEAD
git archive --format=tar.gz --prefix=ferrite/ -o "$K/src/eval-src.targz" ember-eval eval
{ git rev-parse --short HEAD; echo "branch ember-pilot"; echo "eval $(git rev-parse --short ember-eval)"; } > "$K/src/COMMIT.txt"
[ -f "$K/src/dataset-metadata.json" ] || echo '{"title": "ember-pilot-src", "id": "vamsikrishna00007/ember-pilot-src", "isPrivate": true, "licenses": [{"name": "other"}]}' > "$K/src/dataset-metadata.json"
cp ember/pilot/kaggle/train/* "$K/run_train/"
cp ember/pilot/kaggle/eval/* "$K/run_eval/"
set -a; . <(grep -E '^(KAGGLE_API_TOKEN|KAGGLE_USERNAME)=' /c/Users/dasari/Documents/Programs/ai-projects/.env | sed 's/\r$//'); set +a
export KAGGLE_USERNAME=vamsikrishna00007
cd "$K"
if [ "$CREATE" = 1 ]; then
  $KG datasets create -p src -q >/dev/null
else
  $KG datasets version -p src -m "$(head -1 src/COMMIT.txt)" -q >/dev/null
fi
for i in $(seq 1 30); do
  s=$($KG datasets status vamsikrishna00007/ember-pilot-src 2>&1)
  [ "$s" = "ready" ] && break; sleep 10
done
echo "dataset: $s, commit $(head -1 src/COMMIT.txt)"
sleep 20
if [ "$1" = train ]; then
  $KG kernels push -p run_train --accelerator NvidiaTeslaT4 2>&1 | tail -1
else
  $KG kernels push -p run_eval 2>&1 | tail -1
fi
