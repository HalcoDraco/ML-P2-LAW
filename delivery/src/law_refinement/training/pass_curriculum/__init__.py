"""LAW trained from scratch with a pass curriculum: the share of single-pass updates, P(M=1), changes over training.

schedule.py plans the pass count of every optimizer update (four variants, the released recipe's budgets), train.py
runs it through the lab's Hydra entry point, and evaluate.py scores a checkpoint with the lab's sampling script.
"""
