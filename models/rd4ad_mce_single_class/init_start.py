"""
Author: Michael Harris
Date: 12/06/2025
Description: This file should be the only configurable part of the model information that relates to where and how it is stored.

IDEAS:
- have this file generate a has based on a seed and the model filename so that you can't generate the same file twice
- this file generates the hash, the ModelManager.py file checks the results for it
"""
import subprocess
import sys

# call train.py
subprocess.run(['python', 'train.py'])

# call eval.py
subprocess.run(['python', 'eval.py'])

#call multi eval:
# subprocess.run(['python', 'multi_eval.py'])