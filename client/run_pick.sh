# Source this file with free or guarded to select the terminal launcher.
_multivla_client_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
case "${1:-guarded}" in
  free|guarded) MULTIVLA_PICK_MODE=${1:-guarded} ;;
  *) echo "Usage: source client/run_pick.sh [free|guarded]" >&2; return 2 ;;
esac
MULTIVLA_PICK_CLIENT_DIR=$_multivla_client_dir
unset _multivla_client_dir
run_pick() {
  bash "$MULTIVLA_PICK_CLIENT_DIR/start_$MULTIVLA_PICK_MODE.sh" "$@"
}
