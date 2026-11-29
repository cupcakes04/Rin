"""M5 step 3: 30 random pool candidates with SAM3's forklift boxes above 0.5, for a person's look."""
from rin import Master, curate, viewer

m = Master("workspace/store")
cands = m.run("20261128-160352-curate.dedupe-c39b")
thirty = curate.random(m, cands, n=30, seed=0)
viewer.show(m, thirty, name="m5_pool_look", labels=[m.run("20261128-161751-sam3.concept-119f")],
            label_scores=(0.5, 1.0))
print("FRAMES", thirty.id)
