# -*- coding: utf-8 -*-
"""Lightweight live folder watcher with write-stability verification for cold-atom image streams.

Supports:
- 'abs_triplet': watches a flat folder and emits complete 3-frame (Atoms, Light, Dark) triplets.
- 'freq_subfolders': watches immediate frequency subfolders and emits triplets tagged with parsed frequency.
- 'single_frame': watches a flat folder and emits single images (e.g., fluorescence TOF).
"""

from pathlib import Path

from cold_atom_fit.absorption_tof_core import IMAGE_EXTENSIONS, _classify_triplet_role, _natural_key
from cold_atom_fit.frequency_scan_core import parse_frequency_from_name


class FolderTripletWatcher:
    """Poll-based directory watcher that emits newly stabilized image groups exactly once."""

    def __init__(
        self,
        folder: Path,
        *,
        mode="abs_triplet",
        background_path: Path = None,
        stability_polls: int = 2,
    ):
        self.folder = Path(folder)
        self.mode = mode
        self.background_resolved = Path(background_path).resolve() if background_path else None
        self.stability_polls = max(1, int(stability_polls))
        self.reset()

    def reset(self):
        self._file_state = {}  # Path -> (last_size, stable_count)
        self._emitted_keys = set()
        self._consumed_files = set()
        self._subfolder_counts = {}

    def _list_stable_images(self, directory: Path):
        if not directory.is_dir():
            return []
        candidates = sorted(
            [
                p
                for p in directory.iterdir()
                if p.is_file()
                and p.suffix.lower() in IMAGE_EXTENSIONS
                and (self.background_resolved is None or p.resolve() != self.background_resolved)
            ],
            key=_natural_key,
        )
        stable = []
        for path in candidates:
            try:
                size = path.stat().st_size
            except OSError:
                continue
            if size <= 0:
                continue
            prev = self._file_state.get(path)
            if prev is not None and prev[0] == size:
                cnt = prev[1] + 1
            else:
                cnt = 1
            self._file_state[path] = (size, cnt)
            if cnt >= self.stability_polls:
                stable.append(path)
        return stable

    def _extract_new_triplets_from_dir(self, directory: Path, freq_val=None):
        stable = [p for p in self._list_stable_images(directory) if p not in self._consumed_files]
        if len(stable) < 3:
            return []

        # First pair any complete keyword-tagged triplets (atoms / light / dark)
        tagged = {}
        tag_order = []
        untagged = []
        for p in stable:
            role, key = _classify_triplet_role(p.stem)
            if role is not None:
                if key not in tagged:
                    tagged[key] = {}
                    tag_order.append(key)
                if role not in tagged[key]:
                    tagged[key][role] = p
            else:
                untagged.append(p)

        emitted = []
        for key in tag_order:
            grp = tagged[key]
            if set(grp.keys()) == {"atoms", "light", "dark"}:
                uniq_key = (str(directory.resolve()), str(grp["atoms"]), str(grp["light"]), str(grp["dark"]))
                if uniq_key not in self._emitted_keys:
                    self._emitted_keys.add(uniq_key)
                    self._consumed_files.update((grp["atoms"], grp["light"], grp["dark"]))
                    rep_idx = self._subfolder_counts.get(directory, 0) + 1
                    self._subfolder_counts[directory] = rep_idx
                    item = {
                        "label": key if key else f"live_{rep_idx:02d}",
                        "atoms": grp["atoms"],
                        "light": grp["light"],
                        "dark": grp["dark"],
                        "repeat_index": rep_idx,
                    }
                    if freq_val is not None:
                        item["frequency"] = float(freq_val)
                        item["label"] = f"{freq_val:g} (r{rep_idx}) {item['label']}"
                    emitted.append(item)

        # Pair remaining completely untagged stable files sequentially in chunks of 3
        n_full = len(untagged) // 3
        for i in range(n_full):
            a, l, d = untagged[3 * i], untagged[3 * i + 1], untagged[3 * i + 2]
            uniq_key = (str(directory.resolve()), str(a), str(l), str(d))
            if uniq_key not in self._emitted_keys:
                self._emitted_keys.add(uniq_key)
                self._consumed_files.update((a, l, d))
                rep_idx = self._subfolder_counts.get(directory, 0) + 1
                self._subfolder_counts[directory] = rep_idx
                item = {
                    "label": f"live_{rep_idx:02d}",
                    "atoms": a,
                    "light": l,
                    "dark": d,
                    "repeat_index": rep_idx,
                }
                if freq_val is not None:
                    item["frequency"] = float(freq_val)
                    item["label"] = f"{freq_val:g} (r{rep_idx})"
                emitted.append(item)
        return emitted

    def poll_new(self):
        """Scan directory once and return list of newly stabilized items ready for fitting."""
        if not self.folder.is_dir():
            return []

        if self.mode == "single_frame":
            stable = [p for p in self._list_stable_images(self.folder) if p not in self._consumed_files]
            out = []
            for p in stable:
                self._consumed_files.add(p)
                out.append({"label": p.stem, "frame": p})
            return out

        if self.mode == "freq_subfolders":
            subdirs = sorted([p for p in self.folder.iterdir() if p.is_dir()], key=_natural_key)
            emitted = []
            for idx, sub in enumerate(subdirs):
                freq_val = parse_frequency_from_name(sub.name)
                if freq_val is None:
                    freq_val = float(idx)
                emitted.extend(self._extract_new_triplets_from_dir(sub, freq_val=freq_val))
            return emitted

        # Default: flat 'abs_triplet'
        return self._extract_new_triplets_from_dir(self.folder, freq_val=None)
