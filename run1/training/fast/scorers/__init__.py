"""The two model-backed scorers of the RL reward, as offline batch tools and thin adapters.

    cwupid_score.py   (not in the public release) frozen Cwupid 1.2: every raw output the adopted quality score uses, one JSON line an image
    judge_score.py    the compliance judge H1b: one graded level, 1 to 5, for (untouched, result, request)
    adapters.py       the functions that fit training.fast.reward.adapters.CwupidQuality and CallableJudge

Start with README.md in this folder. Importing this package loads no model, no image library and no Torch.
Nothing in training/fast/reward/ is changed by it.
"""
