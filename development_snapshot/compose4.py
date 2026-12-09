"""Exploratory composition using both previously validation-selected weights, with no refitting."""
import json
import numpy as np
from gemini_prior4 import prepare,R
from duel4 import run
if __name__=="__main__":
    _,z,_,c=prepare("paper")
    w=json.loads((R/"gemini_prior4_freeze.json").read_text())["weights"]
    z*=np.where(c<256,*w).astype("f")[:,None]
    run("paper",json.loads((R/"duel4_freeze.json").read_text())["chosen"],prior=z)
