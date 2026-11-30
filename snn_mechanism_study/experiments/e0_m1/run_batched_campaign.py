"""Start, inspect, pause, or resume the approved background E0 batches."""

import argparse
import json
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable]="1"

from .batch_campaign import create_campaign, request_pause, worker
from .campaign_process import launch_worker, status


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    start=sub.add_parser("start")
    start.add_argument("--study-date",required=True)
    start.add_argument("--development",action="store_true")
    start.add_argument("--development-pause-after",type=int)
    for name in ("worker","resume","status","pause"):
        command=sub.add_parser(name)
        command.add_argument("run_directory",type=Path)
        if name == "pause":
            command.add_argument("--after-batch",action="store_true")
    args=parser.parse_args()
    if args.command == "start":
        if args.development_pause_after is not None and not args.development:
            parser.error("A numeric pause threshold is only for development acceptance")
        root=create_campaign(args.study_date,args.development)
        if args.development_pause_after is not None:
            request_pause(root,after_completed=args.development_pause_after)
        record=launch_worker(root)
        value={"run_directory":str(root),"launch":record}
    elif args.command == "worker":
        return worker(args.run_directory)
    elif args.command == "resume":
        value={"run_directory":str(args.run_directory.resolve()),"launch":launch_worker(args.run_directory)}
    elif args.command == "pause":
        value=request_pause(args.run_directory,args.after_batch)
    else:
        value=status(args.run_directory)
    print(json.dumps(value,ensure_ascii=False,indent=2),flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
