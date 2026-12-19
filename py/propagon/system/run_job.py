"""Command line for :class:`propagon.system.scale.Campaign` jobs::

    python -m propagon.system.run_job run    campaign.json 17   # job 17 (e.g. $SLURM_ARRAY_TASK_ID)
    python -m propagon.system.run_job status campaign.json
"""
import sys

from .scale import _main

if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
