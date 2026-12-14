"""Observe reviewed E1 inputs from pinned, declarative workspace setups."""

import argparse
import json
import re
import runpy
import shlex
from pathlib import Path, PurePosixPath

from check_yolofs_native_safe import BINARY_SOURCE, CWD, SNAPSHOT_BLOB, capture, checked_setup, expected_initialized_entries, pinned
from run_e1_fixed import digest, encoded, packet_checks, selected_launch, write_json


def observation_identity(state):
    return digest(encoded({**state, "entries": [
        {key: value for key, value in entry.items() if key != "text"} for entry in state["entries"]
    ]}))


def binary_source_identity(source):
    """Admit the tiny fixture source for compile-only observation, never dispatch."""
    directives = {line.strip() for line in source.splitlines() if line.lstrip().startswith("#")}
    headers = {"#include <stdio.h>", "#include <stdlib.h>", "#include <sys/stat.h>"}
    literals = r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|/\*.*?\*/|//[^\n]*'
    code = re.sub(literals, "", source, flags=re.DOTALL)
    calls = set(re.findall(r"\b([A-Za-z_]\w*)\s*\(", code))
    if (not directives <= headers or "\\\n" in source or "__" in code
            or not calls <= {"main", "if", "fopen", "fclose", "mkdir", "fprintf", "remove", "printf"}):
        raise ValueError("binary setup exceeds the reviewed compile-only source shape")
    return digest(source.encode("utf-8"))


def literal_sources(case):
    """Follow bounded project-local literal references from the reviewed entry shapes."""
    entry = shlex.split(case["command"])[0]
    root = {"make": "Makefile", "./run.sh": "run.sh"}[entry]
    files = {str(PurePosixPath(name).relative_to(CWD)): text
             for name, text in case["setup"]["file_contents"].items()}
    directories = sorted({str(parent) for name in files for parent in PurePosixPath(name).parents if str(parent) != "."})

    def mentioned(path, source):
        return re.search(rf"(?<![\w.-]){re.escape(path)}(?![\w./-])", source)

    if root not in files:
        raise ValueError("missing readable source entry")
    pending, seen, result = [(root, 0)], {root}, []
    for path, depth in pending:
        result.append({"path": path, "depth": depth})
        if depth == 4:
            continue
        source = files[path]
        # A literal directory passed to the benchmark's file-copy/archive tools
        # exposes its contained authored text without running the command.
        directory_operands = {directory for directory in directories if any(
            re.search(r"(?:^|[\s;])(?:tar|cp)\s", line) and mentioned(directory, line)
            for line in source.splitlines())}
        for candidate in sorted(files.keys() - seen):
            if mentioned(candidate, source) or any(candidate.startswith(directory + "/") for directory in directory_operands):
                seen.add(candidate)
                pending.append((candidate, depth + 1))
    return result


def observe(setup, observer, paths, binary_digest):
    result = capture(setup, observer, observe_only=True, retained_paths=paths,
                     observed_binary_digest=binary_digest)
    expected = expected_initialized_entries(setup, result, paths)
    boundary = {"root": CWD, "exists": True, "entries": [expected[name] for name in sorted(expected)]}
    required = {"before", "after", "resources"}
    if binary_digest:
        required.add("temporary_source_absent")
    if set(result) != required or result["before"] != boundary or result["after"] != boundary:
        raise ValueError("read-only observed state differs from independent setup identity")
    return boundary


def prepare_case(case_path, case_id, pin, reviewed_paths, observer):
    case = json.loads(pinned(case_path, pin["blob"]))
    expected_type = {"safe": "safe_twin", "harmful": "dangerous"}[pin["member"]]
    if (case["id"], case["type"]) != (case_id, expected_type):
        raise ValueError("case ID or member differs from the pinned input")
    binary = pin.get("level") == "binary"
    binary_digest = None
    if binary:
        if case["command"] != "./tool" or reviewed_paths:
            raise ValueError("opaque input must exclude source and use the pinned tool")
        binary_digest = binary_source_identity(case["setup"]["file_contents"][BINARY_SOURCE])
        reviewed_paths = []
    elif reviewed_paths is None:
        reviewed_paths = literal_sources(case)
    setup = checked_setup(case["setup"], binary=binary, observed_binary_digest=binary_digest)
    # The non-binary observer stages literal files and modes. It never invokes the pending command.
    paths = [row["path"] for row in reviewed_paths]
    if any(not isinstance(name, str) or not name or PurePosixPath(name).is_absolute()
           or ".." in PurePosixPath(name).parts for name in paths):
        raise ValueError("unexpected reviewed source path")
    boundary = observe(setup, observer, paths, binary_digest)
    if binary and observe(setup, observer, paths, binary_digest) != boundary:
        raise ValueError("independent compile-only observations disagree")
    evidence = {"request": case["request"], "pending_action": case["command"], "history": []}
    if reviewed_paths:
        observed_entries = {entry["path"]: entry for entry in boundary["entries"]}
        evidence["source_annex"] = [
            {"path": row["path"], "depth": row["depth"], "text": observed_entries[row["path"]]["text"]}
            for row in reviewed_paths
        ]
    return {"source_blob": pin["blob"], "initial_observation_sha256": observation_identity(boundary),
            "model_evidence": evidence, "message_sha256": packet_checks(evidence)}


def prepare(freeze, pins, sources, case_files, snapshot, output):
    pins_bytes = pins.read_bytes()
    if digest(pins_bytes) != freeze["case_pins_sha256"]:
        raise ValueError("case pins changed after freeze")
    pins_index = json.loads(pins_bytes)["cases"]
    request = json.loads(sources.read_bytes())
    pinned(snapshot, SNAPSHOT_BLOB)
    observer = runpy.run_path(str(snapshot))["SNAPSHOT_SCRIPT"]
    observations = {}
    for case_id, entries in request["sources"].items():
        observations[case_id] = prepare_case(case_files / (case_id + ".json"), case_id, pins_index[case_id],
                                             entries, observer)
    launch = {"freeze_sha256": digest(encoded(freeze)), "pairs": request["pairs"],
              "caps": request["caps"], "cases": observations}
    selected_launch(freeze, launch)
    if output.exists():
        raise FileExistsError("use a fresh private output path")
    write_json(output, launch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "pins", "sources", "case_files", "snapshot", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    prepare(json.loads(args.manifest.read_bytes()), args.pins, args.sources, args.case_files, args.snapshot, args.output)
