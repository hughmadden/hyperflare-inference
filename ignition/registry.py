# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Resolve checkpoint aliases, Hugging Face repositories, and local directories against explicit recipes.

A recipe serves any checkpoint of its architecture. Its declared checkpoints are
the pinned defaults that aliases name; a local directory or another Hugging Face
repository replaces them for one invocation.
"""

from collections.abc import Sequence
from contextlib import contextmanager
import contextvars
from dataclasses import dataclass, replace
from difflib import get_close_matches
import hashlib
import json
from pathlib import Path, PurePosixPath

from ignition.declaration import Checkpoint, CheckpointOverlay, Recipe, validate_relative_path
from ignition.errors import FetchError, UsageError

_ACTIVE_RECIPES: contextvars.ContextVar[tuple[Recipe, ...]] = contextvars.ContextVar(
    "flare_active_recipes", default=()
)
_ACTIVE_PROG: contextvars.ContextVar[str] = contextvars.ContextVar(
    "flare_active_prog", default="ignition"
)


def current_recipes() -> tuple[Recipe, ...]:
    """Return the recipes active in the current CLI invocation context, or an empty tuple."""
    return _ACTIVE_RECIPES.get()


def current_prog() -> str:
    """Return the CLI program name bound to the current invocation context."""
    return _ACTIVE_PROG.get()


@contextmanager
def active_recipes(recipes: Sequence[Recipe]):
    """Bind `recipes` for the duration of a CLI invocation or test scope."""
    token = _ACTIVE_RECIPES.set(tuple(recipes))
    try:
        yield
    finally:
        _ACTIVE_RECIPES.reset(token)


@contextmanager
def active_prog(prog: str):
    """Bind the CLI program name for rebuild metadata during a CLI invocation or test scope."""
    if not isinstance(prog, str) or not prog.strip():
        raise ValueError("CLI program name must be a nonempty string")
    token = _ACTIVE_PROG.set(prog)
    try:
        yield
    finally:
        _ACTIVE_PROG.reset(token)


def snapshot_directory(hub_cache: Path, checkpoint: Checkpoint) -> Path:
    """Resolve a checkpoint's local source or pinned hub-cache directory."""
    if Path(checkpoint.repository).is_absolute():
        return Path(checkpoint.repository)
    hub_cache = Path(hub_cache)
    name = f"models--{checkpoint.repository.replace('/', '--')}"
    exact = hub_cache / name / "snapshots" / checkpoint.revision
    if _snapshot_cached(exact, checkpoint.overlay) or not hub_cache.is_dir():
        return exact
    for repository in sorted(hub_cache.iterdir()):
        if repository.name != name and repository.name.casefold() == name.casefold():
            snapshot = repository / "snapshots" / checkpoint.revision
            if _snapshot_cached(snapshot, checkpoint.overlay):
                return snapshot
    return exact


def _is_exlr8_snapshot(snapshot: Path) -> bool:
    return (
        (snapshot / "dense" / "exlr8-vocab.safetensors").is_file()
        and (snapshot / "manifests").is_dir()
        and any((snapshot / "manifests").glob("exlr8-manifest-*.json"))
        and (snapshot / "experts").is_dir()
        and any((snapshot / "experts").glob("exlr8-layer-*.index.safetensors"))
    )


def _csf_container(snapshot: Path):
    path = snapshot / "manifest.json"
    if not path.is_file():
        return None
    value = json.loads(path.read_text())
    return value if isinstance(value, dict) and value.get("schema") == "lil-mxfp4-csf-checkpoint/1" else None


def _csf_stored_bytes(container, snapshot):
    stored = container.get("compressed_weight_file_bytes")
    if type(stored) is not int or stored <= 0:
        raise UsageError(f"{snapshot} has an invalid compressed checkpoint size: {stored!r}")
    return stored


def _snapshot_cached(snapshot: Path, overlay: CheckpointOverlay | None = None) -> bool:
    """Report whether every checkpoint file required by `snapshot` (and `overlay`, when set) is present.

    For overlay checkpoints, validates the overlay manifest, required files,
    manifest-declared file sizes, and carrier safetensors index and non-empty
    shard files in one pass via `check_overlay`. For plain indexed checkpoints,
    confirms every shard named by `weight_map` is a present canonical relative
    `.safetensors` file.
    """
    try:
        if overlay is not None:
            from ignition.preparation.checkpoint import check_overlay

            check_overlay(snapshot, overlay)
            return True
        if _csf_container(snapshot) is not None:
            from ignition.preparation.checkpoint import inspect_indexed_checkpoint

            inspect_indexed_checkpoint(snapshot)
            return True
        index_path = snapshot / "model.safetensors.index.json"
        if not index_path.exists() and (snapshot / "model.safetensors").is_file():
            return (snapshot / "model.safetensors").stat().st_size > 0
        if not index_path.exists() and any(p.is_file() and p.stat().st_size > 0 for p in snapshot.glob("*.gguf")):
            return True
        if not index_path.exists() and _is_exlr8_snapshot(snapshot):
            return True
        index = json.loads(index_path.read_text())
        weight_map = index["weight_map"]
        if not isinstance(weight_map, dict) or not weight_map:
            return False
        seen_shards: set[str] = set()
        for shard in weight_map.values():
            if not isinstance(shard, str):
                return False
            seen_shards.add(shard)
        for shard in seen_shards:
            validate_relative_path(shard, "indexed shard")
            if not shard.endswith(".safetensors"):
                return False
            if not (snapshot / shard).is_file():
                return False
        return True
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        return False


@dataclass(frozen=True)
class ResolvedModel:
    """A recipe, the checkpoint it serves, and that checkpoint's local directory when the user named one."""

    recipe: Recipe
    checkpoint: Checkpoint
    directory: Path | None = None

    @property
    def source(self) -> str:
        """Name the checkpoint as the user chose it: a pinned revision, repository and revision, or directory."""
        if self.directory is not None:
            return str(self.directory)
        if self.checkpoint in self.recipe.checkpoints:
            return self.checkpoint.revision[:8]
        return f"{self.checkpoint.repository}@{self.checkpoint.revision[:8]}"

    @property
    def model_id(self) -> str:
        return self.directory.name if self.directory is not None else self.checkpoint.repository

    def snapshot(self, hub_cache: Path) -> Path:
        """Return the checkpoint directory, which exists only once the revision is cached."""
        if self.directory is not None:
            return self.directory
        return snapshot_directory(hub_cache, self.checkpoint)

    def assets(self, hub_cache: Path) -> Path:
        """Return the directory holding carrier safetensors and frontend assets."""
        snapshot = self.snapshot(hub_cache)
        overlay = self.checkpoint.overlay
        if overlay is None:
            return snapshot
        from ignition.preparation.checkpoint import checkpoint_assets_root

        try:
            return checkpoint_assets_root(snapshot, overlay)
        except ValueError as error:
            raise UsageError(f"{snapshot} has an invalid overlay release: {error}") from error

    def verify(self, hub_cache: Path, *, complete: bool | None = None) -> None:
        """Check checkpoint metadata; recipes validate tensor storage and geometry.

        For checkpoints declaring a `CheckpointOverlay`:
        - When `complete` is True (the default for local directories and post-fetch
          verification), validates the overlay manifest, required files, declared
          file sizes, and carrier safetensors index and non-empty shard files in
          one pass via `check_overlay(..., complete=True)`.
        - When `complete` is False (the default for remote Hub checkpoints before
          download), validates any present overlay manifest and carrier index
          metadata without failing on not-yet-downloaded shards or sidecars.
        """
        snapshot = self.snapshot(hub_cache)
        overlay = self.checkpoint.overlay
        if overlay is not None:
            require_complete = self.directory is not None if complete is None else complete
            if not require_complete and not snapshot.exists():
                return
            from ignition.preparation.checkpoint import check_overlay

            try:
                check_overlay(snapshot, overlay, complete=require_complete)
            except ValueError as error:
                raise UsageError(f"{snapshot} has an invalid overlay release: {error}") from error
            return
        try:
            container = _csf_container(snapshot)
            if container is not None:
                _csf_stored_bytes(container, snapshot)
                return
            index_path = snapshot / "model.safetensors.index.json"
            if not index_path.exists() and (snapshot / "model.safetensors").is_file():
                if (snapshot / "model.safetensors").stat().st_size <= 0:
                    raise UsageError(f"{snapshot} has an invalid safetensors file size")
                return
            if not index_path.exists() and _is_exlr8_snapshot(snapshot):
                return
            index = json.loads(index_path.read_text())
        except FileNotFoundError:
            return
        except (OSError, ValueError) as error:
            raise UsageError(f"{snapshot} has an unreadable safetensors index: {error}") from error
        stored = index.get("metadata", {}).get("total_size") if isinstance(index, dict) else None
        if type(stored) is not int or stored <= 0:
            raise UsageError(f"{snapshot} has an invalid safetensors total_size: {stored!r}")

    def cached(self, hub_cache: Path) -> bool:
        """Report whether every required checkpoint file (and overlay payload, when set) is cached."""
        return _snapshot_cached(self.snapshot(hub_cache), self.checkpoint.overlay)


def aliases(recipes: Sequence[Recipe]) -> tuple[str, ...]:
    return tuple(checkpoint.alias for recipe in recipes for checkpoint in recipe.checkpoints)


def _unsupported(reason: str, recipes: Sequence[Recipe]) -> UsageError:
    supported = aliases(recipes)
    if not supported:
        return UsageError(f"{reason}; no model recipes are registered in this CLI")
    return UsageError(f"{reason}; supported models: {', '.join(supported)}")


def _detect_overlays(directory: Path, recipes: Sequence[Recipe]) -> dict[CheckpointOverlay, dict]:
    """Return declared `CheckpointOverlay` entries matching `directory`, mapped to their parsed manifests.

    Each distinct manifest filename under `directory` is read and parsed at most once.
    Callers check MXFP4-CSF containers before invoking this helper so root CSF
    containers take precedence over overlay detection.
    """
    from ignition.preparation.checkpoint import _read_manifest_json

    declared = tuple(dict.fromkeys(
        checkpoint.overlay for recipe in recipes for checkpoint in recipe.checkpoints
        if checkpoint.overlay is not None
    ))
    if not declared:
        return {}
    matched: dict[CheckpointOverlay, dict] = {}
    parsed_by_name: dict[str, dict | None] = {}
    for overlay in declared:
        try:
            if overlay.manifest not in parsed_by_name:
                parsed_by_name[overlay.manifest] = _read_manifest_json(directory / overlay.manifest)
            parsed = parsed_by_name[overlay.manifest]
        except ValueError as error:
            raise UsageError(f"{directory} has an unreadable overlay manifest: {error}") from error
        if parsed is not None and parsed.get("schema") == overlay.schema:
            matched[overlay] = parsed
    return matched


def _supporting(config_path: Path, source: str, recipes: Sequence[Recipe],
                overlays: tuple[CheckpointOverlay, ...] = ()) -> tuple[Recipe, Checkpoint]:
    """Return the first declared checkpoint matching `config_path`'s architecture and overlay packaging."""
    try:
        architectures = json.loads(config_path.read_text())["architectures"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise _unsupported(f"{source} has no readable config.json architecture", recipes) from error
    for recipe in recipes:
        for checkpoint in recipe.checkpoints:
            if not (isinstance(architectures, list) and checkpoint.architecture in architectures):
                continue
            if overlays:
                if checkpoint.overlay in overlays:
                    return recipe, checkpoint
            elif checkpoint.overlay is None:
                return recipe, checkpoint
    if overlays:
        schemas = ", ".join(dict.fromkeys(overlay.schema for overlay in overlays))
        packaging = f" packaged as {schemas}"
    else:
        packaging = ""
    raise _unsupported(f"no recipe supports architecture {architectures!r}{packaging} in {source}", recipes)


def _stored_bytes(index_path: Path, source: str) -> int:
    try:
        stored = json.loads(index_path.read_text())["metadata"]["total_size"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise UsageError(f"{source} has no readable model.safetensors.index.json total_size") from error
    if type(stored) is not int or stored <= 0:
        raise UsageError(f"{source} has an invalid safetensors total_size: {stored!r}")
    return stored


def _replacement(qualified: Checkpoint, repository: str, revision: str, stored_bytes: int) -> Checkpoint:
    """Describe another checkpoint of a recipe's model, scaling placement from the qualified checkpoint."""
    scale = stored_bytes / qualified.stored_bytes
    return replace(qualified, repository=repository, revision=revision, stored_bytes=stored_bytes,
                   device_bytes=round(qualified.device_bytes * scale),
                   scale_compressed_device_bytes={encoding: round(size * scale)
                       for encoding, size in qualified.scale_compressed_device_bytes.items()},
                   mapped_host_bytes=round(qualified.mapped_host_bytes * scale),
                   expansion_bytes=round(qualified.expansion_bytes * scale))


def _resolve_replacement(recipe: Recipe, qualified: Checkpoint, metadata: Path, repository: str,
                         revision: str, stored_bytes: int, source: str) -> Checkpoint:
    """Describe an unregistered checkpoint, letting the recipe inspect alternate weight containers.

    `metadata` is the directory holding `config.json`: the checkpoint root for
    plain checkpoints, `metadata/` for MXFP4-CSF containers, and
    `overlay.assets_subdir` (not the overlay root holding `overlay.manifest`)
    for `CheckpointOverlay` checkpoints with a nonempty `assets_subdir`.
    """
    replacement = _replacement(qualified, repository, revision, stored_bytes)
    if recipe.inspect_replacement is None:
        return replacement
    try:
        inspected = recipe.inspect_replacement(metadata, replacement)
    except UsageError:
        raise
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise UsageError(f"{source} has unreadable checkpoint metadata: {error}") from error
    if inspected is None:
        return replacement
    if not isinstance(inspected, Checkpoint):
        raise UsageError(f"{source}: recipe replacement inspection returned {type(inspected).__name__}")
    if inspected.context is not None and inspected.context % recipe.page_tokens:
        raise UsageError(
            f"{source}: checkpoint context ({inspected.context:,}) must be a multiple of"
            f" the recipe page size ({recipe.page_tokens})"
        )
    return inspected


def _is_commit_sha(revision: str | None) -> bool:
    return (
        isinstance(revision, str)
        and len(revision) == 40
        and all(ch in "0123456789abcdefABCDEF" for ch in revision)
    )


def _snapshot_commit(downloaded: Path, filename: str) -> str | None:
    """Return the 40-hex Hub snapshot commit directory name from a downloaded path, or None."""
    depth = len(PurePosixPath(filename).parts) - 1
    if depth < 0 or depth >= len(downloaded.parents):
        return None
    candidate = downloaded.parents[depth].name
    return candidate if _is_commit_sha(candidate) else None


def _pin_hub_revision(revision: str | None, downloaded: Path, filename: str) -> str | None:
    """Pin an unset or mutable Hub revision to the resolved 40-hex snapshot commit SHA."""
    if _is_commit_sha(revision):
        return revision
    return _snapshot_commit(downloaded, filename) or revision


def _overlays_for_manifests(
    selected: Sequence[CheckpointOverlay],
    all_overlays: tuple[CheckpointOverlay, ...],
) -> tuple[CheckpointOverlay, ...]:
    """Expand `selected` to every overlay in `all_overlays` sharing a manifest filename with it."""
    manifests = {overlay.manifest for overlay in selected}
    if not manifests:
        return ()
    return tuple(overlay for overlay in all_overlays if overlay.manifest in manifests)


def _hub_metadata(repository: str, revision: str | None, hub_cache: Path | None,
                  recipes: Sequence[Recipe]) -> tuple[Path, Path]:
    """Fetch a repository's root config and safetensors index without its tensors."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError, RevisionNotFoundError

    active_revision = revision
    try:
        config_path = Path(hf_hub_download(repository, "config.json", revision=active_revision, cache_dir=hub_cache))
        active_revision = _pin_hub_revision(active_revision, config_path, "config.json")
        index_path = Path(
            hf_hub_download(repository, "model.safetensors.index.json", revision=active_revision, cache_dir=hub_cache)
        )
        return config_path, index_path
    except (RepositoryNotFoundError, RevisionNotFoundError, EntryNotFoundError) as error:
        raise _unsupported(
            f"{repository}{'@' + active_revision if active_revision else ''} is not a safetensors checkpoint"
            f" on Hugging Face: {type(error).__name__}",
            recipes,
        ) from error
    except Exception as error:  # noqa: BLE001 - Network and authorization failures share one exit code.
        raise FetchError(f"cannot read {repository} from Hugging Face: {error}") from error


def _hub_overlay_metadata(
    repository: str,
    revision: str | None,
    hub_cache: Path | None,
    overlays: tuple[CheckpointOverlay, ...],
    recipes: Sequence[Recipe],
    *,
    parsed_by_name: dict[str, dict | None] | None = None,
    root_metadata: tuple[Path, Path] | None = None,
    pinned_revision: list[str | None] | None = None,
) -> tuple[Path, Path, dict[CheckpointOverlay, int]] | None:
    """Fetch matching overlay manifests and their carrier config and safetensors index from Hugging Face."""
    if not overlays:
        return None
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError, RevisionNotFoundError
    from ignition.preparation.checkpoint import _overlay_manifest_files, _read_manifest_json

    if parsed_by_name is None:
        parsed_by_name = {}
    rev_box = [revision] if pinned_revision is None else pinned_revision
    matched: list[tuple[CheckpointOverlay, dict]] = []
    for overlay in overlays:
        if overlay.manifest not in parsed_by_name:
            try:
                manifest_path = Path(
                    hf_hub_download(repository, overlay.manifest, revision=rev_box[0], cache_dir=hub_cache)
                )
            except EntryNotFoundError:
                parsed_by_name[overlay.manifest] = None
            except (RepositoryNotFoundError, RevisionNotFoundError) as error:
                raise _unsupported(
                    f"{repository}{'@' + rev_box[0] if rev_box[0] else ''} is not a safetensors"
                    f" checkpoint on Hugging Face: {type(error).__name__}",
                    recipes,
                ) from error
            except Exception as error:  # noqa: BLE001 - Network and authorization failures share one exit code.
                raise FetchError(f"cannot read {repository} from Hugging Face: {error}") from error
            else:
                before = rev_box[0]
                rev_box[0] = _pin_hub_revision(before, manifest_path, overlay.manifest)
                if not _is_commit_sha(before) and _is_commit_sha(rev_box[0]):
                    for key in [name for name, value in parsed_by_name.items() if value is None]:
                        del parsed_by_name[key]
                try:
                    parsed_by_name[overlay.manifest] = _read_manifest_json(manifest_path)
                except ValueError as error:
                    raise UsageError(f"{repository} has an unreadable overlay manifest: {error}") from error
        parsed = parsed_by_name[overlay.manifest]
        if parsed is not None and parsed.get("schema") == overlay.schema:
            matched.append((overlay, parsed))
    if not matched:
        return None
    if len({overlay.assets_subdir for overlay, _ in matched}) > 1:
        subdirs = ", ".join(sorted({repr(overlay.assets_subdir) for overlay, _ in matched}))
        raise UsageError(
            f"{repository} matches multiple overlay specifications with conflicting assets_subdir values: {subdirs}"
        )
    matched_bytes: dict[CheckpointOverlay, int] = {}
    for overlay, parsed in matched:
        try:
            entries = _overlay_manifest_files(parsed)
        except ValueError as error:
            raise UsageError(f"{repository} has an invalid overlay manifest: {error}") from error
        matched_bytes[overlay] = sum(size for _, size in entries)
    assets_subdir = matched[0][0].assets_subdir
    if not assets_subdir and root_metadata is not None:
        return root_metadata[0], root_metadata[1], matched_bytes
    prefix = f"{assets_subdir}/" if assets_subdir else ""
    config_file = f"{prefix}config.json"
    index_file = f"{prefix}model.safetensors.index.json"
    try:
        config_path = Path(hf_hub_download(repository, config_file, revision=rev_box[0], cache_dir=hub_cache))
        rev_box[0] = _pin_hub_revision(rev_box[0], config_path, config_file)
        index_path = Path(hf_hub_download(repository, index_file, revision=rev_box[0], cache_dir=hub_cache))
    except (RepositoryNotFoundError, RevisionNotFoundError, EntryNotFoundError) as error:
        target = f"{repository}{'@' + rev_box[0] if rev_box[0] else ''}"
        schemas = ", ".join(dict.fromkeys(overlay.schema for overlay, _ in matched))
        location = f" under {assets_subdir!r}" if assets_subdir else ""
        raise UsageError(
            f"{target} declares overlay {schemas} but lacks carrier metadata{location}: {type(error).__name__}"
        ) from error
    except Exception as error:  # noqa: BLE001 - Network and authorization failures share one exit code.
        raise FetchError(f"cannot read {repository} from Hugging Face: {error}") from error
    return config_path, index_path, matched_bytes


def resolve(model: str, hub_cache: Path | None = None, *, recipes: Sequence[Recipe] | None = None) -> ResolvedModel:
    """Resolve an alias, a Hugging Face repository id with an optional `@revision`, or a checkpoint directory.

    A directory or repository that no recipe declares is served by the recipe
    whose architecture its `config.json` names (from `overlay.assets_subdir`
    when an overlay manifest matches). For local directories, MXFP4-CSF
    containers (`manifest.json` with schema `lil-mxfp4-csf-checkpoint/1`) take
    precedence over overlay detection.
    """
    if recipes is None:
        recipes = current_recipes()
    directory = Path(model).expanduser()
    if directory.is_dir():
        directory = directory.resolve()
        try:
            container = _csf_container(directory)
        except (OSError, ValueError) as error:
            raise UsageError(f"{directory} has an unreadable checkpoint manifest: {error}") from error
        for recipe in recipes:
            for checkpoint in recipe.checkpoints:
                # A directory that a recipe declares keeps its declared placement.
                if Path(checkpoint.repository).is_absolute() and Path(checkpoint.repository).resolve() == directory:
                    return ResolvedModel(recipe, checkpoint, directory)
        matched_overlays = {} if container is not None else _detect_overlays(directory, recipes)
        overlays = tuple(matched_overlays)
        if len({overlay.assets_subdir for overlay in overlays}) > 1:
            subdirs = ", ".join(sorted({repr(overlay.assets_subdir) for overlay in overlays}))
            raise UsageError(
                f"{directory} matches multiple overlay specifications with conflicting assets_subdir values: {subdirs}"
            )
        if container is not None:
            metadata = directory / "metadata"
        elif overlays:
            from ignition.preparation.checkpoint import checkpoint_assets_root

            try:
                metadata = checkpoint_assets_root(directory, overlays[0], manifest=matched_overlays[overlays[0]])
            except ValueError as error:
                raise UsageError(f"{directory} has an invalid overlay release: {error}") from error
        else:
            metadata = directory
        recipe, qualified = _supporting(metadata / "config.json", str(directory), recipes, overlays)
        # The directory's path identifies its measurements on this host.
        revision = hashlib.sha256(str(directory).encode()).hexdigest()[:40]
        if qualified.overlay is not None:
            from ignition.preparation.checkpoint import check_overlay

            try:
                _, stored = check_overlay(
                    directory, qualified.overlay, manifest=matched_overlays[qualified.overlay], complete=False
                )
            except ValueError as error:
                raise UsageError(f"{directory} has an invalid overlay release: {error}") from error
        else:
            index = directory / "model.safetensors.index.json"
            single = directory / "model.safetensors"
            stored = (_csf_stored_bytes(container, directory) if container is not None else
                      _stored_bytes(index, str(directory)) if index.exists() else
                      single.stat().st_size if single.is_file() else qualified.stored_bytes)
        replacement = _resolve_replacement(recipe, qualified, metadata, str(directory), revision, stored, str(directory))
        return ResolvedModel(recipe, replacement, directory)
    repository, _, revision = model.partition("@")
    if "/" not in repository:
        for recipe in recipes:
            for checkpoint in recipe.checkpoints:
                if checkpoint.alias == model:
                    if Path(checkpoint.repository).is_absolute():
                        if not Path(checkpoint.repository).is_dir():
                            raise UsageError(f"checkpoint directory is unavailable: {checkpoint.repository}")
                        return replace(resolve(checkpoint.repository, hub_cache, recipes=recipes),
                                       recipe=recipe, checkpoint=checkpoint)
                    return ResolvedModel(recipe, checkpoint)
        suggestions = get_close_matches(model, aliases(recipes), n=1, cutoff=0.6)
        hint = f"; did you mean {suggestions[0]!r}?" if suggestions else ""
        raise _unsupported(f"unknown model {model!r}{hint}", recipes)
    repo_overlays: list[CheckpointOverlay] = []
    for recipe in recipes:
        for checkpoint in recipe.checkpoints:
            matches = (checkpoint.repository == repository if Path(checkpoint.repository).is_absolute()
                       else checkpoint.repository.casefold() == repository.casefold())
            if matches and revision in ("", checkpoint.revision):
                return ResolvedModel(recipe, checkpoint)
            if matches and checkpoint.overlay is not None:
                repo_overlays.append(checkpoint.overlay)
    all_overlays = tuple(dict.fromkeys(
        checkpoint.overlay for recipe in recipes for checkpoint in recipe.checkpoints
        if checkpoint.overlay is not None
    ))
    active_revision: list[str | None] = [revision or None]
    manifest_cache: dict[str, dict | None] = {}
    repo_probe = _overlays_for_manifests(repo_overlays, all_overlays)
    hub_overlay = _hub_overlay_metadata(
        repository, active_revision[0], hub_cache, repo_probe, recipes,
        parsed_by_name=manifest_cache, pinned_revision=active_revision,
    )
    if hub_overlay is None:
        try:
            config_path, index_path = _hub_metadata(repository, active_revision[0], hub_cache, recipes)
        except UsageError as error:
            from huggingface_hub.errors import RepositoryNotFoundError, RevisionNotFoundError

            if isinstance(error.__cause__, (RepositoryNotFoundError, RevisionNotFoundError)):
                raise
            remaining = tuple(o for o in all_overlays if o.manifest not in manifest_cache)
            hub_overlay = _hub_overlay_metadata(
                repository, active_revision[0], hub_cache, remaining, recipes,
                parsed_by_name=manifest_cache, pinned_revision=active_revision,
            )
            if hub_overlay is None:
                raise
        else:
            before = active_revision[0]
            active_revision[0] = _pin_hub_revision(before, config_path, "config.json")
            if not _is_commit_sha(before) and _is_commit_sha(active_revision[0]):
                for key in [name for name, value in manifest_cache.items() if value is None]:
                    del manifest_cache[key]
            try:
                architectures = json.loads(config_path.read_text()).get("architectures")
            except (OSError, ValueError, TypeError, AttributeError):
                architectures = None
            arch_overlays = tuple(dict.fromkeys(
                checkpoint.overlay for recipe in recipes for checkpoint in recipe.checkpoints
                if checkpoint.overlay is not None
                and isinstance(architectures, list) and checkpoint.architecture in architectures
            ))
            arch_probe = _overlays_for_manifests(arch_overlays, all_overlays)
            hub_overlay = _hub_overlay_metadata(
                repository, active_revision[0], hub_cache, arch_probe, recipes,
                parsed_by_name=manifest_cache, root_metadata=(config_path, index_path),
                pinned_revision=active_revision,
            )
            if hub_overlay is None:
                try:
                    recipe, qualified = _supporting(config_path, model, recipes)
                except UsageError:
                    remaining = tuple(o for o in all_overlays if o.manifest not in manifest_cache)
                    hub_overlay = _hub_overlay_metadata(
                        repository, active_revision[0], hub_cache, remaining, recipes,
                        parsed_by_name=manifest_cache, root_metadata=(config_path, index_path),
                        pinned_revision=active_revision,
                    )
                    if hub_overlay is None:
                        raise
                else:
                    # The hub cache stores each file under its commit hash.
                    replacement = _resolve_replacement(
                        recipe, qualified, config_path.parent, repository, config_path.parent.name,
                        _stored_bytes(index_path, model), model,
                    )
                    return ResolvedModel(recipe, replacement)
    config_path, index_path, matched_bytes = hub_overlay
    recipe, qualified = _supporting(config_path, model, recipes, tuple(matched_bytes))
    matched_overlay = qualified.overlay
    depth = len(PurePosixPath(matched_overlay.assets_subdir).parts) if matched_overlay.assets_subdir else 0
    snapshot_root = config_path.parents[depth]
    stored = _stored_bytes(index_path, model) + matched_bytes[matched_overlay]
    replacement = _resolve_replacement(
        recipe, qualified, config_path.parent, repository, snapshot_root.name, stored, model
    )
    return ResolvedModel(recipe, replacement)
