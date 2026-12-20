#!/bin/bash
##set -x

IFS=:
for dir in $PATH; do
  [ -x "$dir/python" ] && printf 'python: %s\n' "$dir/python"
  [ -x "$dir/pip" ]    && printf 'pip:    %s\n' "$dir/pip"
done

echo "VIRTUAL_ENV=${VIRTUAL_ENV:-<unset>}"
echo "CONDA_PREFIX=${CONDA_PREFIX:-<unset>}"

