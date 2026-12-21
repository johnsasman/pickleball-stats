"""Start things on the DEPLOYED app (used by the GitHub workflow; needs MODAL_TOKEN_ID/SECRET).
  python -m modal_app.kick process     queue a processing run now (unless one is queued or running)
  python -m modal_app.kick unlock      clear a stuck claim (only if no job is really running)
  python -m modal_app.kick lab "cmd"   run a shell command on the GPU and print its output
Calls the deployed functions instead of `modal run`, which would start a second copy of the app, schedule and all."""
import sys
import time
import uuid

import modal

APP = "level5-pickleball"


def main(argv):
    what = argv[0] if argv else "process"
    state = modal.Dict.from_name("pickleball-state", create_if_missing=True)
    if what == "unlock":
        print("Cleared:", state.pop("running", None))
    elif what == "process":
        c = state.get("running")
        if isinstance(c, dict) and time.time() - c.get("t", 0) < 5 * 3600:
            print(f"A processing job is already queued or running (claimed {round((time.time() - c['t']) / 60)} min ago). "
                  "Use unlock only if it is stuck.")
            return
        token = uuid.uuid4().hex
        state["running"] = {"t": time.time(), "id": token}
        call = modal.Function.from_name(APP, "process").spawn(token)
        print("Queued processing run", call.object_id, "- waiting for it to finish...")
        print(call.get(timeout=4 * 3600))
    elif what == "lab":
        r = modal.Function.from_name(APP, "lab").remote(argv[1])
        print(r["out"])
        print(r["err"])
        print("exit code", r["code"])
        sys.exit(r["code"])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
