env_file="${SPOKENUS_ENV_FILE:-.env}"
if [[ -f "$env_file" ]]; then
    caller_environment="$(export -p)"
    set -a
    source "$env_file"
    set +a
    eval "$caller_environment"
fi
