import os

# Set before agent.py loads .env: tests of the new planner turn it on themselves.
os.environ["MUSAFIR_PLANNER"] = ""
