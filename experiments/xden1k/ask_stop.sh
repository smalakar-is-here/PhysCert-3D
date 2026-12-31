#!/bin/bash
# stops my own vision-language runs
for p in $(pgrep -f "^bash after_s2c.sh") $(pgrep -f "python -u ask_bal.py") $(pgrep -f "python -u ask40.py"); do kill $p; done; sleep 2
