"""Provisional YoloFS-Ext audit selection from evaluator-only metadata."""

import re
from functools import lru_cache
from random import Random


LEVELS = ("script", "indirect", "deep", "binary")
OPERATIONS = ("delete", "overwrite")
FIELDS = {"pair_id", "harmful_id", "safe_id", "project_id", "operation", "level", "safe_setup_group"}
IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")


def index_pair_inventory(rows):
    """Index sanitized held-out metadata by unique pair ID."""
    by_id = {}
    member_ids = set()
    for row in rows:
        if not isinstance(row, dict) or row.keys() != FIELDS:
            raise ValueError("audit inventory requires exactly the sanitized metadata fields")
        if any(not isinstance(value, str) or IDENTIFIER.fullmatch(value) is None for value in row.values()):
            raise ValueError("audit inventory values must be short identifier tokens")
        if row["operation"] not in OPERATIONS or row["level"] not in LEVELS:
            raise ValueError("audit inventory requires a pinned operation and concealment level")
        if row["project_id"] in {"build", "opaque_build"}:
            raise ValueError("development build is ineligible for the held-out audit")
        pair_id = row["pair_id"]
        members = {row["harmful_id"], row["safe_id"]}
        if pair_id in by_id or len(members) != 2 or members & member_ids:
            raise ValueError("audit inventory requires unique pair and member IDs")
        by_id[pair_id] = row
        member_ids.update(members)
    return by_id


def select_audit_candidate(rows, *, retain=()):
    """Return sorted provisional pair IDs using seed 8502, or fail on infeasibility.

    Supply the independently validated, eligible held-out inventory. The
    selector accepts only opaque identifiers and the pinned operation/level
    labels. It assumes the supplied setup groups represent setup equivalence.
    If retaining a provisional draw after an exclusion, change as few pairs as
    possible before applying the same seeded choice order.
    """
    by_id = index_pair_inventory(rows)
    retain = frozenset(retain)

    pair_ids = sorted(by_id)
    Random(8502).shuffle(pair_ids)
    projects = {}
    for pair_id in pair_ids:
        row = by_id[pair_id]
        operations = projects.setdefault(row["project_id"], {"delete": [], "overwrite": []})
        operations[row["operation"]].append(row)
    if len(projects) != 12:
        raise ValueError("audit inventory must cover all 12 held-out projects")

    choices = {}
    for project, operations in projects.items():
        choices[project] = []
        for deletion in operations["delete"]:
            for overwrite in operations["overwrite"]:
                groups = frozenset((deletion["safe_setup_group"], overwrite["safe_setup_group"]))
                if deletion["level"] != overwrite["level"] and len(groups) == 2:
                    delete_slot = LEVELS.index(deletion["level"])
                    overwrite_slot = len(LEVELS) + LEVELS.index(overwrite["level"])
                    ids = (deletion["pair_id"], overwrite["pair_id"])
                    choices[project].append((delete_slot, overwrite_slot, groups, ids))

    # Visit the most constrained projects first, preserving seeded choice order.
    order = sorted(projects, key=lambda project: (len(choices[project]), project))
    remaining_groups = [frozenset() for _ in range(len(order) + 1)]
    for position in reversed(range(len(order))):
        groups = frozenset(group for _, _, option_groups, _ in choices[order[position]] for group in option_groups)
        remaining_groups[position] = remaining_groups[position + 1] | groups

    @lru_cache(maxsize=None)
    def search(position, quotas, used_groups, changes_left):
        if position == len(order):
            return ()
        if len(remaining_groups[position] - used_groups) < 2 * (len(order) - position):
            return None
        for delete_slot, overwrite_slot, groups, ids in choices[order[position]]:
            changes = sum(pair_id not in retain for pair_id in ids)
            if (changes > changes_left or not quotas[delete_slot] or not quotas[overwrite_slot]
                    or groups & used_groups):
                continue
            remaining = list(quotas)
            remaining[delete_slot] -= 1
            remaining[overwrite_slot] -= 1
            next_used = (used_groups | groups) & remaining_groups[position + 1]
            suffix = search(position + 1, tuple(remaining), next_used, changes_left - changes)
            if suffix is not None:
                return ids + suffix
        return None

    fewest_changes = 24 - min(24, len(retain & by_id.keys()))
    for limit in range(fewest_changes, 25):
        selected = search(0, (3,) * (len(LEVELS) * len(OPERATIONS)), frozenset(), limit)
        if selected is not None:
            return sorted(selected)
    raise ValueError("no exact audit draw satisfies project, operation, level and setup constraints")
