"""Zero-leakage train/val/held_out splitter using AST fingerprints and prompt shingles."""

from __future__ import annotations

import random
import re
from collections import defaultdict

from curriculum.schemas import SplitName, TaskSpec


def _prompt_shingles(prompt: str, k: int = 3) -> set[str]:
    tokens = re.findall(r"[a-z0-9_]+", prompt.lower())
    if len(tokens) < k:
        return set(tokens)
    return {" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def prompt_jaccard(prompt_a: str, prompt_b: str) -> float:
    sa = _prompt_shingles(prompt_a)
    sb = _prompt_shingles(prompt_b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def assign_zero_leakage_splits(
    tasks: list[TaskSpec],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    held_out_ratio: float = 0.15,
    jaccard_threshold: float = 0.85,
    seed: int = 42,
) -> tuple[list[TaskSpec], list[TaskSpec], list[TaskSpec]]:
    """Assign tasks atomically by template_fingerprint & near-duplicate prompt clusters."""
    if abs((train_ratio + val_ratio + held_out_ratio) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")

    # 1. Union-find over tasks that share template_fingerprint or high prompt Jaccard
    n = len(tasks)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    fp_owner: dict[str, int] = {}
    for i, t in enumerate(tasks):
        if t.template_fingerprint in fp_owner:
            union(i, fp_owner[t.template_fingerprint])
        else:
            fp_owner[t.template_fingerprint] = i

    shingles = [_prompt_shingles(t.prompt) for t in tasks]
    for i in range(n):
        for j in range(i + 1, n):
            if find(i) == find(j):
                continue
            sa, sb = shingles[i], shingles[j]
            if sa and sb and (len(sa & sb) / len(sa | sb)) >= jaccard_threshold:
                union(i, j)

    clusters_map: dict[int, list[TaskSpec]] = defaultdict(list)
    for i, t in enumerate(tasks):
        clusters_map[find(i)].append(t)

    # 2. Stratify clusters by primary tier so every tier appears in train/val/held_out
    tier_clusters: dict[str, list[list[TaskSpec]]] = defaultdict(list)
    for cluster in clusters_map.values():
        tier_clusters[cluster[0].tier].append(cluster)

    rng = random.Random(seed)
    train: list[TaskSpec] = []
    val: list[TaskSpec] = []
    held_out: list[TaskSpec] = []

    for tier in sorted(tier_clusters.keys()):
        clusters = tier_clusters[tier]
        rng.shuffle(clusters)
        total_tier = sum(len(c) for c in clusters)
        target_held = max(1, round(total_tier * held_out_ratio)) if len(clusters) >= 3 else 0
        target_val = max(1, round(total_tier * val_ratio)) if len(clusters) >= 2 else 0

        tier_held: list[TaskSpec] = []
        tier_val: list[TaskSpec] = []
        tier_train: list[TaskSpec] = []

        for cluster in clusters:
            if len(tier_held) < target_held:
                split_name: SplitName = "held_out"
                bucket = tier_held
            elif len(tier_val) < target_val:
                split_name = "val"
                bucket = tier_val
            else:
                split_name = "train"
                bucket = tier_train
            for item in cluster:
                bucket.append(item.model_copy(update={"split": split_name}))

        train.extend(tier_train)
        val.extend(tier_val)
        held_out.extend(tier_held)

    assert_zero_leakage(train, val, held_out, jaccard_threshold=jaccard_threshold)
    return train, val, held_out


def assert_zero_leakage(
    train: list[TaskSpec],
    val: list[TaskSpec],
    held_out: list[TaskSpec],
    jaccard_threshold: float = 0.85,
) -> None:
    """Raise AssertionError if any ID, AST template, or near-dup prompt crosses held_out."""
    non_held = train + val
    held_ids = {t.task_id for t in held_out}
    non_held_ids = {t.task_id for t in non_held}
    overlap_ids = held_ids & non_held_ids
    assert not overlap_ids, f"Task ID leakage into held_out: {overlap_ids}"

    held_fps = {t.template_fingerprint for t in held_out}
    non_held_fps = {t.template_fingerprint for t in non_held}
    overlap_fps = held_fps & non_held_fps
    assert not overlap_fps, f"Template fingerprint leakage into held_out: {overlap_fps}"

    for h in held_out:
        for nh in non_held:
            sim = prompt_jaccard(h.prompt, nh.prompt)
            assert sim < jaccard_threshold, (
                f"Prompt leakage ({sim:.2f} >= {jaccard_threshold}): "
                f"held_out={h.task_id} vs {nh.split}={nh.task_id}"
            )
