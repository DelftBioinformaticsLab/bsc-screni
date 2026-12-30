"""The one random seed for the final spatial GRN analysis.

Every random step from the GRN stage on (subsampling, shuffled and random
baselines, null models, Leiden, train/test splits) takes its seed from here.
Chosen once, before any GRN result was seen; never tune it.

Earlier work keeps its own seeds so its results stay reproducible:
the BEP presets in screni.data.feature_selection (42) and the final
cortical depth scripts (0 for the tune/test donor split, 1 for plots).
"""
SEED = 20051006
