python -m pytest -q -p no:cacheprovider $(cat .zzids | tr "\n" " ") 2>&1 | grep -E "^FAILED|passed|failed" | sed "s/ - .*//"
