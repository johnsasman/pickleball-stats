"""Start things on the DEPLOYED app (used by the GitHub workflow; needs MODAL_TOKEN_ID/SECRET).
  python -m modal_app.kick process     start whatever waits now (unless it is being processed)
  python -m modal_app.kick unlock      clear stuck claims (only if no job is really running)
  python -m modal_app.kick lab "cmd"   run a shell command on the GPU and print its output
  python -m modal_app.kick trial M0001 100   compare one card with several on a match's first 100 seconds
Calls the deployed functions instead of `modal run`, which would start a second copy of the app, schedule and all."""
import sys

import modal

APP = "level5-pickleball"


def main(argv):
    what = argv[0] if argv else "process"
    state = modal.Dict.from_name("pickleball-state", create_if_missing=True)
    if what == "unlock":
        for k in [k for k in state.keys() if k == "running" or str(k).startswith("match:")]:
            print("Cleared:", state.pop(k, None))
    elif what == "process":
        ids = modal.Function.from_name(APP, "check").remote()
        print(f"Started {len(ids)} processing jobs; waiting for them to finish..." if ids else
              "Nothing to start: nothing is waiting, or it is already being processed. Use unlock only if a job is stuck.")
        for i in ids:
            print(modal.FunctionCall.from_id(i).get(timeout=4 * 3600))
    elif what == "trial":  # on the trial copy of the app, see trial.py
        print(modal.Function.from_name(f"{APP}-trial", "trial").remote(argv[1], float(argv[2])))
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
