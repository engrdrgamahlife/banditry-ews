"""Draw Fig. 1 (architecture) and Fig. 2 (pipeline) from the final results, so every number on them is current."""
import json, shutil
import config as C, figures as F
V = json.load(open(C.OUT / "results.json"))["values"]
F.architecture("assets/fig_architecture.png", V["EDGE_FLASH_KB"], V.get("M4_INSN_XGB", "n/a"))
F.framework(C.OUT / "figures" / "fig2_pipeline.png", V)
shutil.copy(C.OUT / "figures" / "fig2_pipeline.png", "assets/fig2_pipeline.png")
print("Fig. 1 and Fig. 2 redrawn")
