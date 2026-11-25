"""Fill the README placeholders (TABLES, CLOSED, ROLLDIV, COMPUTE) from the generated tables; usage: fill_readme.py <gpu-hours line>"""
import sys
from pathlib import Path

D = Path("results/stars_diversity_2026-11-23")
r = (D / "README.md").read_text()
t = (D / "tables.md").read_text()
r = r.replace("TABLES", t.split("### Per held-out scene")[0].strip().replace("### ", "#### "))
fam = (D / "closed_loop/family.md").read_text().replace("### ", "#### ")
r = r.replace("CLOSED", fam.strip())
r = r.replace("ROLLDIV", (D / "closed_loop/rollout_diversity.md").read_text().strip())
r = r.replace("COMPUTE", sys.argv[1])
(D / "README.md").write_text(r)
