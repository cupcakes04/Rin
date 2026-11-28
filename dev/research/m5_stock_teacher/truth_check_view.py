"""M5 step 2.7: 20 random frames of the 300, with Smart Spaces' boxes and SAM3's, for a person to judge the truth."""
from rin import Master, curate, viewer

m = Master("workspace/store")
frames = m.run("20261128-113621-curate.random-0390")
twenty = curate.random(m, frames, n=20, seed=1)
viewer.show(m, twenty, name="m5_truth_check", labels=[m.run("20261128-113629-truth.smartspaces-fbeb"),
                                                      m.run("20261128-114018-sam3.concept-ca31")])
print("FRAMES", twenty.id)
