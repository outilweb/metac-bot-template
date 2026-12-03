"""
Settings shared by quick_run.py and main.py. Kept in a module with no heavy
imports, so the light first step of each run (quick_run.py) can read them.
"""

# MiniBench is OFF until the bot is good enough: the first MiniBench a bot
# enters decides Metaculus' performance-based credit grant.
INCLUDE_MINIBENCH = False
