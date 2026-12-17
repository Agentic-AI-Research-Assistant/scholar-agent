"""
decoding.py

Turns per-word label probabilities into BIO tags, either independently
(plain argmax) or as the most likely VALID tag sequence (constrained
Viterbi decoding).

Why constrained decoding:
    The model scores each word independently, so argmax can produce
    tag sequences that are impossible in BIO, for example:
        O      I-Method          (an entity cannot start with I-)
        B-Task I-Method          (an entity cannot change type midway)
    Constrained decoding forbids these transitions and picks the
    highest-probability sequence that obeys them. This is the same rule
    a CRF layer encodes (see the NER lecture), applied only at decoding
    time, so it works on any trained model and does not change training
    or the class-weighted loss.

Allowed transitions:
    - Any tag may be followed by O or by B-X.
    - I-X may only follow B-X or I-X (same type X).
    - A sentence may not start with I-X.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Transition rules
# ---------------------------------------------------------------------------

def build_transition_rules(labels):
    """
    Work out which tag-to-tag transitions are valid in BIO.

    Args:
        labels (list[str]): Label list, indexed by label ID.

    Returns:
        tuple: (allowed, start_allowed) where allowed[i, j] is True if
        tag j may follow tag i, and start_allowed[j] is True if a
        sentence may begin with tag j.
    """
    n = len(labels)
    allowed = np.ones((n, n), dtype=bool)
    start_allowed = np.ones(n, dtype=bool)

    for j, tag in enumerate(labels):
        if not tag.startswith("I-"):
            continue  # O and B- tags can follow anything
        entity_type = tag[2:]
        start_allowed[j] = False  # a sentence cannot open with I-
        for i, prev in enumerate(labels):
            # I-X is only valid after B-X or I-X
            allowed[i, j] = prev in (f"B-{entity_type}", f"I-{entity_type}")

    return allowed, start_allowed


# ---------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------

def viterbi_decode(probs, allowed, start_allowed):
    """
    Find the most probable tag sequence that obeys the BIO rules.

    The score of a sequence is the sum of the log probabilities of its
    tags; invalid transitions get a score of minus infinity.

    Args:
        probs (np.ndarray): Shape (num_words, num_labels), one row of
            label probabilities per word.
        allowed (np.ndarray): Transition matrix from build_transition_rules().
        start_allowed (np.ndarray): Start mask from build_transition_rules().

    Returns:
        list[int]: One label ID per word.
    """
    num_words, num_labels = probs.shape
    if num_words == 0:
        return []

    log_probs = np.log(np.clip(probs, 1e-12, 1.0))  # clip avoids log(0)
    transition = np.where(allowed, 0.0, -np.inf)    # 0 = allowed, -inf = forbidden

    # score[j]: best total score of any valid sequence ending in tag j so far
    score = np.where(start_allowed, log_probs[0], -np.inf)
    backpointers = np.zeros((num_words, num_labels), dtype=int)

    for t in range(1, num_words):
        # candidates[i, j]: best sequence ending in tag i at t-1, then tag j at t
        candidates = score[:, None] + transition
        backpointers[t] = candidates.argmax(axis=0)
        score = candidates.max(axis=0) + log_probs[t]

    # Follow the backpointers from the best final tag
    best = [int(score.argmax())]
    for t in range(num_words - 1, 0, -1):
        best.append(int(backpointers[t, best[-1]]))
    return best[::-1]


def decode(probs, labels, constrained=True, rules=None):
    """
    Turn one sentence's per-word probabilities into BIO tags.

    Args:
        probs (np.ndarray): Shape (num_words, num_labels).
        labels (list[str]): Label list, indexed by label ID.
        constrained (bool): Use Viterbi decoding if True, argmax if False.
        rules (tuple, optional): Precomputed build_transition_rules(labels),
            to avoid rebuilding it for every sentence.

    Returns:
        list[str]: One BIO tag per word.
    """
    if constrained:
        allowed, start_allowed = rules or build_transition_rules(labels)
        ids = viterbi_decode(probs, allowed, start_allowed)
    else:
        ids = probs.argmax(axis=-1).tolist()
    return [labels[i] for i in ids]