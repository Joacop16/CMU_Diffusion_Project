#!/bin/bash
# Print FID/IS and sampling time of every finished eval. Run from the project folder.
# cd /ix1/jmendoza-arenas/jop204/CMU_Diffusion_Project
for f in logs/ev_*.out logs/grid_*.out; do
  echo "== $f"
  grep "Sampling with" "$f" | tail -n 1 | sed 's/.*INFO - __main__ - //'
  grep "FID:" "$f" | tail -n 1 | sed 's/.*INFO - __main__ - //'
done
