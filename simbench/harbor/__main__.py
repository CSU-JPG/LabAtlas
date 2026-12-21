"""Dispatch LabAtlas commands and forward other commands to official Harbor."""
import os
import sys

from .entry import BUNDLED_HARBOR, ROOT, public_main


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    options = {arg.split("=", 1)[0] for arg in args[1:]}
    native_inputs = {"-p", "--path", "-d", "--dataset", "-c", "--config"}
    if args[:1] == ["check"] or (
        args[:1] == ["run"]
        and (options & {"-t", "--task", "--standard", "--reasoning-effort"} or not options & native_inputs)
    ):
        return public_main(args[0], args[1:])

    if not os.access(BUNDLED_HARBOR, os.X_OK):
        sys.exit(f"Offline Harbor is unavailable at {BUNDLED_HARBOR}.")
    os.environ.setdefault("LABATLAS_HARBOR_ROOT", str(ROOT))
    os.execv(BUNDLED_HARBOR, [str(BUNDLED_HARBOR), *args])


if __name__ == "__main__":
    raise SystemExit(main())
