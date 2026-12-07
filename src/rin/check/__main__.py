"""The check page from a terminal:  uv run python -m rin.check serve NAME [--port 8765] [--store workspace/store]"""

import argparse

from rin import Master, check

parser = argparse.ArgumentParser(prog="python -m rin.check")
parser.add_argument("command", choices=["serve"])
parser.add_argument("name", help="the check, as written by check.prepare")
parser.add_argument("--port", type=int, default=8765)
parser.add_argument("--store", default="workspace/store")
args = parser.parse_args()
m = Master(args.store)
task, answers = check.load(m, args.name)
approved = sum(1 for a in answers.values() if a.get("approved_at"))
server = check.serve(m, args.name, port=args.port)
print(f"Check {args.name!r}: {len(task['items'])} frames, {approved} approved. Open http://localhost:{args.port}", flush=True)
server.serve_forever()
