/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Isolated copy-on-write workspaces and 3-way merging for `scout`, `audit`, and `modify`
//! workers.
//!
//! [`WorkspaceBackend`] is implemented by [`OverlayfsBackend`] (Linux rootless user-namespace
//! `overlayfs`): zero-copy isolation over the live repository tree (sharing pre-warmed `target/`
//! read-only through `lowerdir` while writes land in per-worker `upperdir`).

#[cfg(not(target_os = "linux"))]
compile_error!(
    "flare-code workspace isolation requires Linux with unprivileged user namespaces (overlayfs)"
);

use std::{
    collections::{BTreeMap, BTreeSet},
    fs, io,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
};

use ignore::{
    WalkBuilder,
    gitignore::{Gitignore, GitignoreBuilder},
};
use thiserror::Error;

use crate::tools::{OverlayMountSpec, ToolExecutor, build_unified_diff};

static WORKSPACE_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Error)]
pub enum WorkspaceError {
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("workspace command failed: {0}")]
    Command(String),
    #[error("invalid workspace path: {0}")]
    InvalidPath(String),
    #[error("workspace isolation unavailable: {0}")]
    Unavailable(String),
}

/// Summary of one changed file between the pre-fork repository snapshot and a worker workspace.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkspaceFileChange {
    pub rel_path: String,
    pub kind: FileChangeKind,
    pub diff: String,
    pub added_lines: usize,
    pub removed_lines: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileChangeKind {
    Created,
    Modified,
    Deleted,
}

/// Complete diff computed for one isolated workspace or merged worker cohort against pre-fork
/// base state.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WorkspaceDiff {
    pub files: Vec<WorkspaceFileChange>,
    pub combined_diff: String,
    pub total_added: usize,
    pub total_removed: usize,
}

impl WorkspaceDiff {
    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
    }
}

/// 1-indexed inclusive line span covering one conflict-marker region written to disk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConflictSpan {
    pub start_line: usize,
    pub end_line: usize,
}

/// File-level conflict emitted when parallel `modify` workers produce overlapping edits or a
/// modify-vs-delete clash against the pre-fork ancestor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MergeConflict {
    pub rel_path: String,
    pub reason: String,
    pub conflict_spans: Vec<ConflictSpan>,
}

/// Net result of 3-way merging one or more successful worker workspaces into `repo_root`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MergeOutcome {
    pub diff: WorkspaceDiff,
    pub conflicts: Vec<MergeConflict>,
    pub modified_paths: Vec<String>,
    /// True when a single winning worker's `.git/` mutations (e.g. `git init`, `git commit`)
    /// were promoted cleanly into `repo_root/.git/`.
    pub git_promoted: bool,
    /// Non-empty when parallel workers mutated `.git/` and those mutations were intentionally
    /// skipped so one worker's git index cannot overwrite another worker's merged files.
    pub git_discarded_warning: Option<String>,
}

/// Which workspace isolation implementation created a [`BranchWorkspace`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendKind {
    Overlayfs,
}

impl BackendKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Overlayfs => "overlayfs",
        }
    }
}

/// Factory for creating isolated per-worker CoW workspaces over a repository root.
pub trait WorkspaceBackend: Send + Sync {
    fn kind(&self) -> BackendKind;

    /// Creates an isolated workspace mirroring the current live state of `repo_root` (including
    /// uncommitted edits and untracked non-ignored files).
    fn create_branch(
        &self,
        repo_root: &Path,
        branch_index: u32,
    ) -> Result<BranchWorkspace, WorkspaceError>;
}

/// Selects the [`WorkspaceBackend`] for `repo_root`: the Linux rootless userns `overlayfs`
/// backend when the probe verifies it, otherwise an error naming the reason.
pub fn default_workspace_backend(
    repo_root: &Path,
) -> Result<Box<dyn WorkspaceBackend>, WorkspaceError> {
    match OverlayfsBackend::is_available_for(repo_root) {
        Ok(()) => Ok(Box::new(OverlayfsBackend)),
        Err(reason) => Err(WorkspaceError::Unavailable(reason)),
    }
}

enum BranchStorage {
    #[cfg(target_os = "linux")]
    Overlayfs {
        temp_root: PathBuf,
        upper_dir: PathBuf,
        work_dir: PathBuf,
        merged_dir: PathBuf,
    },
}

/// Live isolated workspace belonging to one forked worker. Dropping removes all temporary
/// directories without touching `repo_root`.
pub struct BranchWorkspace {
    repo_root: PathBuf,
    branch_index: u32,
    backend_kind: BackendKind,
    storage: BranchStorage,
}

impl BranchWorkspace {
    pub fn branch_index(&self) -> u32 {
        self.branch_index
    }

    pub fn backend_kind(&self) -> BackendKind {
        self.backend_kind
    }

    /// Immutable canonical repository root (`lowerdir`); do not mutate directly inside a worker.
    pub fn repo_root(&self) -> &Path {
        &self.repo_root
    }

    /// Per-worker overlay write layer (`upperdir`) holding files created or modified inside this
    /// isolated workspace (including gitignored outputs such as temporary test screenshots).
    pub fn upper_dir(&self) -> &Path {
        match &self.storage {
            #[cfg(target_os = "linux")]
            BranchStorage::Overlayfs { upper_dir, .. } => upper_dir,
        }
    }

    /// Builds a read-write [`ToolExecutor`] bound strictly to this worker's isolated overlay.
    pub fn tool_executor(&self, session_log_dir: PathBuf) -> ToolExecutor {
        self.build_tool_executor(session_log_dir, false)
    }

    /// Builds a read-only [`ToolExecutor`] for `scout` forks: the repository source tree is
    /// bind-mounted read-only inside the private mount namespace (with only `target/` writable
    /// via a discarded per-worker overlay so test/check builds still work without touching host
    /// files or allowing source mutations).
    pub fn tool_executor_readonly(&self, session_log_dir: PathBuf) -> ToolExecutor {
        self.build_tool_executor(session_log_dir, true)
    }

    fn build_tool_executor(&self, session_log_dir: PathBuf, read_only: bool) -> ToolExecutor {
        match &self.storage {
            #[cfg(target_os = "linux")]
            BranchStorage::Overlayfs {
                upper_dir,
                work_dir,
                merged_dir,
                ..
            } => {
                if read_only {
                    let _ = fs::create_dir_all(upper_dir.join("target"));
                    let _ = fs::create_dir_all(work_dir.join("target"));
                    let _ = fs::create_dir_all(merged_dir.join("target"));
                    let _ = fs::create_dir_all(upper_dir.join("cargo-target"));
                }
                ToolExecutor::new_overlay(
                    self.repo_root.clone(),
                    OverlayMountSpec {
                        lower_dir: self.repo_root.clone(),
                        upper_dir: upper_dir.clone(),
                        work_dir: work_dir.clone(),
                        merged_dir: merged_dir.clone(),
                        read_only,
                    },
                    session_log_dir,
                )
            }
        }
    }

    /// Computes all non-ignored file creations, modifications, and deletions inside this workspace
    /// compared against the pre-fork base state.
    pub fn diff(&self) -> Result<WorkspaceDiff, WorkspaceError> {
        let changes = self.collect_changes()?;
        Ok(build_workspace_diff(&changes))
    }

    /// Promotes eligible non-ignored file and symlink creations, modifications, and deletions from
    /// this workspace into `repo_root`, preserving Unix file permissions on written files.
    pub fn promote_to_repo(&self) -> Result<WorkspaceDiff, WorkspaceError> {
        let changes = self.collect_changes()?;
        let upper = self.upper_dir();
        for change in &changes {
            let dest = self.repo_root.join(&change.rel_path);
            let mode = match &change.after {
                Some(RawEntryState::File(_)) => unix_file_mode(&upper.join(&change.rel_path)),
                _ => None,
            };
            apply_entry_state(&dest, change.after.as_ref(), mode)?;
        }
        Ok(build_workspace_diff(&changes))
    }

    fn collect_changes(&self) -> Result<Vec<RawFileChange>, WorkspaceError> {
        let gitignore = load_repo_gitignores(&self.repo_root);
        match &self.storage {
            #[cfg(target_os = "linux")]
            BranchStorage::Overlayfs { upper_dir, .. } => {
                collect_overlay_changes(&self.repo_root, upper_dir, gitignore.as_ref())
            }
        }
    }
}

impl Drop for BranchWorkspace {
    fn drop(&mut self) {
        match &self.storage {
            #[cfg(target_os = "linux")]
            BranchStorage::Overlayfs { temp_root, .. } => {
                let _ = fs::remove_dir_all(temp_root);
            }
        }
    }
}

/// Merges one or more successful isolated worker workspaces into `repo_root` against their
/// shared pre-fork base state.
///
/// - When `persist_all` is `true`, requires exactly one workspace and applies its entire accepted
///   CoW worktree as-is (`.git/`, gitignored outputs, symlinks, empty directories, deletions, and
///   Unix file modes) while keeping [`MergeOutcome::diff`] filtered to non-ignored files. Passing
///   `persist_all = true` with multiple workspaces returns [`WorkspaceError::Command`].
/// - When `persist_all` is `false`, promotes or 3-way merges eligible non-ignored files only
///   (discarding gitignored files, `.git/`, and build caches):
///   - Disjoint file changes and non-overlapping same-file hunks merge cleanly and apply atomically.
///   - Overlapping same-file edits write standard `<<<<<<< <label_a>` / `=======` / `>>>>>>> <label_b>`
///     conflict markers directly into the target file on disk and report exact 1-indexed line spans
///     in [`MergeOutcome::conflicts`].
///   - Modify-vs-delete clashes keep the modified version on disk and record a conflict.
pub fn merge_workspaces_into_repo(
    repo_root: &Path,
    workspaces: &[(String, &BranchWorkspace)],
    persist_all: bool,
) -> Result<MergeOutcome, WorkspaceError> {
    if workspaces.is_empty() {
        return Ok(MergeOutcome::default());
    }

    if persist_all {
        if workspaces.len() > 1 {
            return Err(WorkspaceError::Command(
                "persist_all=true requires a single modify worker and cannot be combined with parallel modify calls"
                    .into(),
            ));
        }
        let ws = workspaces[0].1;
        let changes = ws.collect_changes()?;
        let modified_paths: Vec<String> = changes.iter().map(|c| c.rel_path.clone()).collect();
        let diff = build_workspace_diff(&changes);
        let git_promoted = apply_accepted_overlay(repo_root, ws.upper_dir())?;
        return Ok(MergeOutcome {
            diff,
            conflicts: Vec::new(),
            modified_paths,
            git_promoted,
            git_discarded_warning: None,
        });
    }

    struct PerPathEdits {
        base: Option<RawEntryState>,
        edits: Vec<(String, Option<RawEntryState>, Option<u32>)>,
    }

    let mut by_path: BTreeMap<String, PerPathEdits> = BTreeMap::new();
    for (label, ws) in workspaces {
        let changes = ws.collect_changes()?;
        let upper = ws.upper_dir();
        for change in changes {
            let mode = match &change.after {
                Some(RawEntryState::File(_)) => unix_file_mode(&upper.join(&change.rel_path)),
                _ => None,
            };
            let entry = by_path
                .entry(change.rel_path)
                .or_insert_with(|| PerPathEdits {
                    base: change.before,
                    edits: Vec::new(),
                });
            entry.edits.push((label.clone(), change.after, mode));
        }
    }

    let mut net_changes: Vec<RawFileChange> = Vec::new();
    let mut conflicts: Vec<MergeConflict> = Vec::new();
    let mut modified_paths: Vec<String> = Vec::new();

    for (rel_path, entry) in by_path {
        let dest = repo_root.join(&rel_path);
        let (final_after, final_mode): (Option<RawEntryState>, Option<u32>) = if entry.edits.len() == 1 {
            let (_, after, mode) = entry.edits.into_iter().next().unwrap();
            (after, mode)
        } else {
            let first = &entry.edits[0].1;
            let first_mode = entry.edits[0].2;
            if entry.edits.iter().all(|(_, after, _)| after == first) {
                (first.clone(), first_mode)
            } else {
                let mut file_modifiers: Vec<(String, Vec<u8>)> = Vec::new();
                let mut symlink_modifiers: Vec<(String, PathBuf)> = Vec::new();
                let mut first_non_delete: Option<(String, RawEntryState, Option<u32>)> = None;
                let mut modifier_mode: Option<u32> = None;
                let mut deleters: Vec<String> = Vec::new();
                for (label, after, mode) in entry.edits {
                    match after {
                        Some(RawEntryState::File(bytes)) => {
                            if modifier_mode.is_none() {
                                modifier_mode = mode;
                            }
                            if first_non_delete.is_none() {
                                first_non_delete =
                                    Some((label.clone(), RawEntryState::File(bytes.clone()), mode));
                            }
                            file_modifiers.push((label, bytes));
                        }
                        Some(RawEntryState::Symlink(target)) => {
                            if first_non_delete.is_none() {
                                first_non_delete = Some((
                                    label.clone(),
                                    RawEntryState::Symlink(target.clone()),
                                    None,
                                ));
                            }
                            symlink_modifiers.push((label, target));
                        }
                        None => deleters.push(label),
                    }
                }

                if !symlink_modifiers.is_empty() {
                    let (kept_label, kept_state, kept_mode) = first_non_delete
                        .expect("non-empty symlink_modifiers implies at least one non-delete");
                    let mut all_labels: Vec<&str> = symlink_modifiers
                        .iter()
                        .map(|(l, _)| l.as_str())
                        .chain(file_modifiers.iter().map(|(l, _)| l.as_str()))
                        .collect();
                    let reason = if !deleters.is_empty() {
                        format!(
                            "symlink conflict on {rel_path} between {} and deletion ({}); kept {kept_label}",
                            all_labels.join(", "),
                            deleters.join(", ")
                        )
                    } else {
                        all_labels.sort_unstable();
                        format!(
                            "symlink conflict on {rel_path} between {}; kept {kept_label}",
                            all_labels.join(", ")
                        )
                    };
                    conflicts.push(MergeConflict {
                        rel_path: rel_path.clone(),
                        reason,
                        conflict_spans: Vec::new(),
                    });
                    (Some(kept_state), kept_mode)
                } else if file_modifiers.is_empty() {
                    (None, None)
                } else {
                    let base_file_bytes = match &entry.base {
                        Some(RawEntryState::File(bytes)) => Some(bytes.as_slice()),
                        _ => None,
                    };
                    let MergedFileResult {
                        bytes: merged_bytes,
                        mut text_conflicts,
                        binary_conflict,
                    } = merge_modified_versions(&rel_path, base_file_bytes, &file_modifiers)?;

                    if !deleters.is_empty() {
                        let mod_labels: Vec<&str> =
                            file_modifiers.iter().map(|(l, _)| l.as_str()).collect();
                        let reason = if !text_conflicts.is_empty() {
                            format!(
                                "overlapping edits ({}) and deletion ({}); kept merged file with conflict markers",
                                mod_labels.join(", "),
                                deleters.join(", ")
                            )
                        } else {
                            format!(
                                "modified by {} vs deleted by {}; kept modified file",
                                mod_labels.join(", "),
                                deleters.join(", ")
                            )
                        };
                        if text_conflicts.is_empty() {
                            let line_count = std::str::from_utf8(&merged_bytes)
                                .map(|t| t.lines().count().clamp(1, 20))
                                .unwrap_or(1);
                            text_conflicts.push(ConflictSpan {
                                start_line: 1,
                                end_line: line_count,
                            });
                        }
                        conflicts.push(MergeConflict {
                            rel_path: rel_path.clone(),
                            reason,
                            conflict_spans: text_conflicts,
                        });
                    } else if let Some(bin_reason) = binary_conflict {
                        conflicts.push(MergeConflict {
                            rel_path: rel_path.clone(),
                            reason: bin_reason,
                            conflict_spans: Vec::new(),
                        });
                    } else if !text_conflicts.is_empty() {
                        let labels: Vec<&str> =
                            file_modifiers.iter().map(|(l, _)| l.as_str()).collect();
                        conflicts.push(MergeConflict {
                            rel_path: rel_path.clone(),
                            reason: format!(
                                "overlapping edits between {} ({} conflict hunk(s))",
                                labels.join(", "),
                                text_conflicts.len()
                            ),
                            conflict_spans: text_conflicts,
                        });
                    }

                    (Some(RawEntryState::File(merged_bytes)), modifier_mode)
                }
            }
        };

        apply_entry_state(&dest, final_after.as_ref(), final_mode)?;

        if entry.base.as_ref() != final_after.as_ref() {
            modified_paths.push(rel_path.clone());
            net_changes.push(RawFileChange {
                rel_path,
                before: entry.base,
                after: final_after,
            });
        }
    }

    let git_mutators: Vec<&str> = workspaces
        .iter()
        .filter(|(_, ws)| overlay_has_git_mutations(ws.upper_dir()))
        .map(|(label, _)| label.as_str())
        .collect();
    let git_discarded_warning = (!git_mutators.is_empty()).then(|| {
        if workspaces.len() == 1 {
            "Skipped .git/ changes because `modify` was called with `persist_all: false` (the default); call `modify` with `{\"task\": \"...\", \"persist_all\": true}` as a single `modify` call to persist `.git/` history.".to_owned()
        } else {
            format!(
                "Skipped .git/ changes from parallel `modify` worker(s) ({}); call `modify` with `{{\"task\": \"...\", \"persist_all\": true}}` as a single `modify` call so `.git/` history reflects the merged tree.",
                git_mutators.join(", ")
            )
        }
    });

    let diff = build_workspace_diff(&net_changes);
    Ok(MergeOutcome {
        diff,
        conflicts,
        modified_paths,
        git_promoted: false,
        git_discarded_warning,
    })
}

struct MergedFileResult {
    bytes: Vec<u8>,
    text_conflicts: Vec<ConflictSpan>,
    binary_conflict: Option<String>,
}

fn merge_modified_versions(
    rel_path: &str,
    base: Option<&[u8]>,
    modifiers: &[(String, Vec<u8>)],
) -> Result<MergedFileResult, WorkspaceError> {
    let base_bytes = base.unwrap_or(&[]);
    let (mut current_label, mut current_bytes) = modifiers[0].clone();
    let mut binary_conflict: Option<String> = None;

    for (next_label, next_bytes) in &modifiers[1..] {
        if &current_bytes == next_bytes {
            continue;
        }
        let base_text = std::str::from_utf8(base_bytes);
        let cur_text = std::str::from_utf8(&current_bytes);
        let nxt_text = std::str::from_utf8(next_bytes);
        match (base_text, cur_text, nxt_text) {
            (Ok(b), Ok(c), Ok(n)) => {
                let (merged, _had_conflict) =
                    three_way_merge_text(&current_label, c, b, next_label, n)?;
                current_bytes = merged.into_bytes();
                current_label = format!("{current_label}+{next_label}");
            }
            _ => {
                binary_conflict = Some(format!(
                    "binary file conflict on {rel_path} between {current_label} and {next_label}; kept {current_label}"
                ));
            }
        }
    }

    let spans = std::str::from_utf8(&current_bytes)
        .map(extract_conflict_spans)
        .unwrap_or_default();
    Ok(MergedFileResult {
        bytes: current_bytes,
        text_conflicts: spans,
        binary_conflict,
    })
}

fn three_way_merge_text(
    label_a: &str,
    text_a: &str,
    base: &str,
    label_b: &str,
    text_b: &str,
) -> Result<(String, bool), WorkspaceError> {
    let temp = create_unique_temp_dir("flare-code-merge")?;
    let path_a = temp.join("a");
    let path_base = temp.join("base");
    let path_b = temp.join("b");
    let res = (|| -> Result<Option<(String, bool)>, WorkspaceError> {
        fs::write(&path_a, text_a.as_bytes())?;
        fs::write(&path_base, base.as_bytes())?;
        fs::write(&path_b, text_b.as_bytes())?;
        let out = Command::new("git")
            .args(["merge-file", "-p", "-L", label_a, "-L", "base", "-L", label_b])
            .arg(&path_a)
            .arg(&path_base)
            .arg(&path_b)
            .output();
        match out {
            Ok(output) => {
                let code = output.status.code().unwrap_or(255);
                if code == 0 {
                    Ok(Some((
                        String::from_utf8_lossy(&output.stdout).into_owned(),
                        false,
                    )))
                } else if (1..=127).contains(&code) {
                    Ok(Some((
                        String::from_utf8_lossy(&output.stdout).into_owned(),
                        true,
                    )))
                } else {
                    Ok(None)
                }
            }
            Err(_) => Ok(None),
        }
    })();
    let _ = fs::remove_dir_all(&temp);

    if let Ok(Some(merged)) = res {
        return Ok(merged);
    }
    Ok(fallback_three_way_merge(label_a, text_a, base, label_b, text_b))
}

/// Deterministic line-level 3-way fallback used only when `git merge-file` is unavailable.
///
/// Preserves exact line endings (`\n` vs no trailing newline), compares each side against `base`
/// per edit hunk so non-overlapping edits merge cleanly, and avoids emitting empty conflict blocks.
fn fallback_three_way_merge(
    label_a: &str,
    text_a: &str,
    base: &str,
    label_b: &str,
    text_b: &str,
) -> (String, bool) {
    if text_a == text_b {
        return (text_a.to_owned(), false);
    }
    if text_a == base {
        return (text_b.to_owned(), false);
    }
    if text_b == base {
        return (text_a.to_owned(), false);
    }

    let base_lines: Vec<&str> = base.split_inclusive('\n').collect();
    let lines_a: Vec<&str> = text_a.split_inclusive('\n').collect();
    let lines_b: Vec<&str> = text_b.split_inclusive('\n').collect();

    let hunks_a = compute_line_hunks(&base_lines, &lines_a);
    let hunks_b = compute_line_hunks(&base_lines, &lines_b);

    let mut out = String::with_capacity(text_a.len().max(text_b.len()));
    let mut had_conflict = false;
    let mut base_pos = 0usize;
    let mut ia = 0usize;
    let mut ib = 0usize;

    while ia < hunks_a.len() || ib < hunks_b.len() {
        match (hunks_a.get(ia), hunks_b.get(ib)) {
            (Some(ha), None) => {
                for line in &base_lines[base_pos..ha.base_start] {
                    out.push_str(line);
                }
                for line in &lines_a[ha.new_start..ha.new_end] {
                    out.push_str(line);
                }
                base_pos = ha.base_end;
                ia += 1;
            }
            (None, Some(hb)) => {
                for line in &base_lines[base_pos..hb.base_start] {
                    out.push_str(line);
                }
                for line in &lines_b[hb.new_start..hb.new_end] {
                    out.push_str(line);
                }
                base_pos = hb.base_end;
                ib += 1;
            }
            (Some(ha), Some(hb)) => {
                // Non-overlapping hunk from A strictly before B.
                if ha.base_end < hb.base_start
                    || (ha.base_end == hb.base_start && ha.base_start < hb.base_start)
                {
                    for line in &base_lines[base_pos..ha.base_start] {
                        out.push_str(line);
                    }
                    for line in &lines_a[ha.new_start..ha.new_end] {
                        out.push_str(line);
                    }
                    base_pos = ha.base_end;
                    ia += 1;
                    continue;
                }
                // Non-overlapping hunk from B strictly before A.
                if hb.base_end < ha.base_start
                    || (hb.base_end == ha.base_start && hb.base_start < ha.base_start)
                {
                    for line in &base_lines[base_pos..hb.base_start] {
                        out.push_str(line);
                    }
                    for line in &lines_b[hb.new_start..hb.new_end] {
                        out.push_str(line);
                    }
                    base_pos = hb.base_end;
                    ib += 1;
                    continue;
                }

                // Coalesce any chain of overlapping or co-located hunks across A and B.
                let span_start = ha.base_start.min(hb.base_start);
                let mut span_end = ha.base_end.max(hb.base_end);
                let start_ia = ia;
                let start_ib = ib;
                ia += 1;
                ib += 1;
                loop {
                    let mut grew = false;
                    while ia < hunks_a.len() && hunks_a[ia].base_start <= span_end {
                        if hunks_a[ia].base_start == span_end
                            && hunks_a[ia].base_end > span_end
                            && span_start < span_end
                        {
                            break;
                        }
                        span_end = span_end.max(hunks_a[ia].base_end);
                        ia += 1;
                        grew = true;
                    }
                    while ib < hunks_b.len() && hunks_b[ib].base_start <= span_end {
                        if hunks_b[ib].base_start == span_end
                            && hunks_b[ib].base_end > span_end
                            && span_start < span_end
                        {
                            break;
                        }
                        span_end = span_end.max(hunks_b[ib].base_end);
                        ib += 1;
                        grew = true;
                    }
                    if !grew {
                        break;
                    }
                }

                for line in &base_lines[base_pos..span_start] {
                    out.push_str(line);
                }

                let side_a = apply_hunks_in_span(
                    &base_lines,
                    &lines_a,
                    &hunks_a[start_ia..ia],
                    span_start,
                    span_end,
                );
                let side_b = apply_hunks_in_span(
                    &base_lines,
                    &lines_b,
                    &hunks_b[start_ib..ib],
                    span_start,
                    span_end,
                );
                if side_a == side_b {
                    out.push_str(&side_a);
                } else {
                    if !out.is_empty() && !out.ends_with('\n') {
                        out.push('\n');
                    }
                    out.push_str(&format!("<<<<<<< {label_a}\n"));
                    out.push_str(&side_a);
                    if !side_a.is_empty() && !side_a.ends_with('\n') {
                        out.push('\n');
                    }
                    out.push_str("=======\n");
                    out.push_str(&side_b);
                    if !side_b.is_empty() && !side_b.ends_with('\n') {
                        out.push('\n');
                    }
                    out.push_str(&format!(">>>>>>> {label_b}\n"));
                    had_conflict = true;
                }
                base_pos = span_end;
            }
            (None, None) => break,
        }
    }

    for line in &base_lines[base_pos..] {
        out.push_str(line);
    }
    (out, had_conflict)
}

#[derive(Clone, Copy, Debug)]
struct LineHunk {
    base_start: usize,
    base_end: usize,
    new_start: usize,
    new_end: usize,
}

fn apply_hunks_in_span(
    base_lines: &[&str],
    new_lines: &[&str],
    hunks: &[LineHunk],
    span_start: usize,
    span_end: usize,
) -> String {
    let mut out = String::new();
    let mut pos = span_start;
    for h in hunks {
        for line in &base_lines[pos..h.base_start] {
            out.push_str(line);
        }
        for line in &new_lines[h.new_start..h.new_end] {
            out.push_str(line);
        }
        pos = h.base_end;
    }
    for line in &base_lines[pos..span_end] {
        out.push_str(line);
    }
    out
}

/// Computes minimal replacement hunks transforming `base` into `target`.
fn compute_line_hunks(base: &[&str], target: &[&str]) -> Vec<LineHunk> {
    let mut prefix = 0usize;
    while prefix < base.len() && prefix < target.len() && base[prefix] == target[prefix] {
        prefix += 1;
    }
    let mut suffix = 0usize;
    while suffix < base.len() - prefix
        && suffix < target.len() - prefix
        && base[base.len() - 1 - suffix] == target[target.len() - 1 - suffix]
    {
        suffix += 1;
    }
    let base_mid = &base[prefix..base.len() - suffix];
    let target_mid = &target[prefix..target.len() - suffix];
    if base_mid.is_empty() && target_mid.is_empty() {
        return Vec::new();
    }
    // Bound DP table size (~4M cells) to keep fallback memory bounded on huge files.
    const MAX_LCS_CELLS: usize = 4_000_000;
    if base_mid.is_empty()
        || target_mid.is_empty()
        || base_mid.len().saturating_mul(target_mid.len()) > MAX_LCS_CELLS
    {
        return vec![LineHunk {
            base_start: prefix,
            base_end: base.len() - suffix,
            new_start: prefix,
            new_end: target.len() - suffix,
        }];
    }

    let n = base_mid.len();
    let m = target_mid.len();
    let stride = m + 1;
    let mut dp = vec![0u32; (n + 1) * stride];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            dp[i * stride + j] = if base_mid[i] == target_mid[j] {
                dp[(i + 1) * stride + (j + 1)] + 1
            } else {
                dp[(i + 1) * stride + j].max(dp[i * stride + (j + 1)])
            };
        }
    }

    let mut hunks = Vec::new();
    let mut i = 0usize;
    let mut j = 0usize;
    while i < n || j < m {
        if i < n && j < m && base_mid[i] == target_mid[j] {
            i += 1;
            j += 1;
            continue;
        }
        let b_start = i;
        let t_start = j;
        while i < n || j < m {
            if i < n && j < m && base_mid[i] == target_mid[j] {
                break;
            }
            if i < n && (j == m || dp[(i + 1) * stride + j] >= dp[i * stride + (j + 1)]) {
                i += 1;
            } else {
                j += 1;
            }
        }
        hunks.push(LineHunk {
            base_start: prefix + b_start,
            base_end: prefix + i,
            new_start: prefix + t_start,
            new_end: prefix + j,
        });
    }
    hunks
}

/// Scans merged text for standard `<<<<<<<` .. `>>>>>>>` conflict blocks and returns their
/// 1-indexed inclusive line ranges.
pub fn extract_conflict_spans(text: &str) -> Vec<ConflictSpan> {
    let mut spans = Vec::new();
    let mut open_start: Option<usize> = None;
    for (idx, line) in text.lines().enumerate() {
        let line_no = idx + 1;
        if line.starts_with("<<<<<<<") && open_start.is_none() {
            open_start = Some(line_no);
        } else if line.starts_with(">>>>>>>")
            && let Some(start) = open_start.take()
        {
            spans.push(ConflictSpan {
                start_line: start,
                end_line: line_no,
            });
        }
    }
    if let Some(start) = open_start {
        let total = text.lines().count().max(start);
        spans.push(ConflictSpan {
            start_line: start,
            end_line: total,
        });
    }
    spans
}

fn entry_state_diff_bytes(state: Option<&RawEntryState>) -> Vec<u8> {
    match state {
        Some(RawEntryState::File(bytes)) => bytes.clone(),
        Some(RawEntryState::Symlink(target)) => {
            format!("symlink -> {}\n", target.display()).into_bytes()
        }
        None => Vec::new(),
    }
}

fn build_workspace_diff(changes: &[RawFileChange]) -> WorkspaceDiff {
    let mut out = WorkspaceDiff::default();
    for change in changes {
        let before_bytes = entry_state_diff_bytes(change.before.as_ref());
        let after_bytes = entry_state_diff_bytes(change.after.as_ref());
        let kind = match (&change.before, &change.after) {
            (None, Some(_)) => FileChangeKind::Created,
            (Some(_), Some(_)) => FileChangeKind::Modified,
            (_, None) => FileChangeKind::Deleted,
        };
        let (diff, added, removed) =
            format_bytes_diff(&change.rel_path, &before_bytes, &after_bytes);
        out.total_added += added;
        out.total_removed += removed;
        if !diff.is_empty() {
            out.combined_diff.push_str(&diff);
        }
        out.files.push(WorkspaceFileChange {
            rel_path: change.rel_path.clone(),
            kind,
            diff,
            added_lines: added,
            removed_lines: removed,
        });
    }
    out
}

/// Linux rootless user-namespace `overlayfs` backend.
#[cfg(target_os = "linux")]
#[derive(Clone, Copy, Debug, Default)]
pub struct OverlayfsBackend;

#[cfg(target_os = "linux")]
impl OverlayfsBackend {
    /// Verifies that `unshare --user --map-root-user --mount` can mount `overlay` with
    /// `userxattr` over `repo_root` using `std::env::temp_dir()`. Returns the failure reason on
    /// `Err` so callers can report why workspace isolation is unavailable.
    pub fn is_available_for(repo_root: &Path) -> Result<(), String> {
        let canonical = fs::canonicalize(repo_root).unwrap_or_else(|_| repo_root.to_path_buf());
        let Some(root_str) = canonical.to_str() else {
            return Err("repository path is not valid UTF-8".to_owned());
        };
        if root_str.contains(':') || root_str.contains(',') {
            return Err(format!(
                "repository path {root_str:?} contains ':' or ',', which collide with overlayfs mount options"
            ));
        }
        let probe_root = match create_unique_temp_dir("flare-code-ovprobe") {
            Ok(probe_root) => probe_root,
            Err(err) => {
                return Err(format!("cannot create overlayfs probe directory: {err}"));
            }
        };
        let upper = probe_root.join("upper");
        let work = probe_root.join("work");
        let merged = probe_root.join("merged");
        let mut failure: Option<String> = None;
        for dir in [&upper, &work, &merged] {
            if let Err(err) = fs::create_dir_all(dir) {
                failure = Some(format!("cannot create {}: {err}", dir.display()));
                break;
            }
        }
        if failure.is_none()
            && !upper
                .to_str()
                .is_some_and(|s| !s.contains(':') && !s.contains(','))
        {
            failure = Some("overlayfs probe upper directory path contains ':' or ','".to_owned());
        }
        if failure.is_none() {
            match Command::new("unshare")
                .args([
                    "--user",
                    "--map-root-user",
                    "--mount",
                    "/bin/sh",
                    "-c",
                    "mount -t overlay overlay -o \"userxattr,lowerdir=$1,upperdir=$2,workdir=$3\" \"$4\" && mount --bind \"$4\" \"$1\"",
                    "--",
                ])
                .arg(&canonical)
                .arg(&upper)
                .arg(&work)
                .arg(&merged)
                .output()
            {
                Ok(output) if output.status.success() => {}
                Ok(output) => {
                    failure = Some(format!(
                        "unshare --user --map-root-user --mount overlayfs probe failed ({}): {}",
                        output.status,
                        String::from_utf8_lossy(&output.stderr).trim()
                    ));
                }
                Err(err) => failure = Some(format!("cannot run unshare: {err}")),
            }
        }
        let _ = fs::remove_dir_all(&probe_root);
        match failure {
            Some(reason) => Err(reason),
            None => Ok(()),
        }
    }
}

#[cfg(target_os = "linux")]
impl WorkspaceBackend for OverlayfsBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Overlayfs
    }

    fn create_branch(
        &self,
        repo_root: &Path,
        branch_index: u32,
    ) -> Result<BranchWorkspace, WorkspaceError> {
        let canonical = fs::canonicalize(repo_root)?;
        let temp_root = create_unique_temp_dir(&format!("flare-code-ov-b{branch_index}"))?;
        let upper_dir = temp_root.join("upper");
        let work_dir = temp_root.join("work");
        let merged_dir = temp_root.join("merged");
        fs::create_dir_all(&upper_dir)?;
        fs::create_dir_all(&work_dir)?;
        fs::create_dir_all(&merged_dir)?;
        Ok(BranchWorkspace {
            repo_root: canonical,
            branch_index,
            backend_kind: BackendKind::Overlayfs,
            storage: BranchStorage::Overlayfs {
                temp_root,
                upper_dir,
                work_dir,
                merged_dir,
            },
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum RawEntryState {
    File(Vec<u8>),
    Symlink(PathBuf),
}

struct RawFileChange {
    rel_path: String,
    before: Option<RawEntryState>,
    after: Option<RawEntryState>,
}

fn read_entry_state(path: &Path, meta: &fs::Metadata) -> Option<RawEntryState> {
    if meta.file_type().is_symlink() {
        fs::read_link(path).ok().map(RawEntryState::Symlink)
    } else if meta.is_file() {
        fs::read(path).ok().map(RawEntryState::File)
    } else {
        None
    }
}

fn read_path_entry_state(path: &Path) -> Option<RawEntryState> {
    let meta = fs::symlink_metadata(path).ok()?;
    read_entry_state(path, &meta)
}

fn create_unique_temp_dir(prefix: &str) -> Result<PathBuf, WorkspaceError> {
    let base = std::env::temp_dir();
    let pid = std::process::id();
    for _ in 0..32 {
        let seq = WORKSPACE_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = base.join(format!("{prefix}-{pid}-{seq}"));
        match fs::create_dir(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(WorkspaceError::Io(err)),
        }
    }
    Err(WorkspaceError::Command(format!(
        "failed to create unique temporary directory for {prefix}"
    )))
}

fn is_always_ignored_dir_name(name: &std::ffi::OsStr) -> bool {
    name == ".git"
        || name == "target"
        || name == ".venv"
        || name == "node_modules"
        || name == "__pycache__"
}

/// Loads all `.gitignore` files under `repo_root` (top-level and nested) so overlayfs upperdir
/// diffs respect nested ignore rules.
fn load_repo_gitignores(repo_root: &Path) -> Option<Gitignore> {
    let mut builder = GitignoreBuilder::new(repo_root);
    let mut found_any = false;
    let mut walker = WalkBuilder::new(repo_root);
    walker
        .hidden(false)
        .git_ignore(true)
        .git_global(false)
        .git_exclude(true)
        .ignore(false)
        .parents(false)
        .require_git(false)
        .filter_entry(|entry| {
            let name = entry.file_name();
            if name == ".git" {
                return false;
            }
            if entry.file_type().is_some_and(|ft| ft.is_dir()) && is_always_ignored_dir_name(name)
            {
                return false;
            }
            true
        });
    for entry in walker.build().flatten() {
        if entry.file_type().is_some_and(|ft| ft.is_file())
            && entry.file_name() == ".gitignore"
        {
            let _ = builder.add(entry.path());
            found_any = true;
        }
    }
    if found_any {
        builder.build().ok()
    } else {
        None
    }
}

fn is_ignored_rel(
    repo_root: &Path,
    rel: &Path,
    is_dir: bool,
    gitignore: Option<&Gitignore>,
) -> bool {
    if rel
        .components()
        .any(|c| matches!(c, std::path::Component::Normal(name) if is_always_ignored_dir_name(name)))
    {
        return true;
    }
    gitignore.is_some_and(|gi| {
        gi.matched_path_or_any_parents(repo_root.join(rel), is_dir)
            .is_ignore()
    })
}

#[cfg(target_os = "linux")]
pub(crate) fn is_overlay_whiteout(path: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    fs::symlink_metadata(path).is_ok_and(|meta| {
        const S_IFMT: u32 = 0o170000;
        const S_IFCHR: u32 = 0o020000;
        (meta.mode() & S_IFMT) == S_IFCHR && meta.rdev() == 0
    })
}

/// Checks whether a Linux `overlayfs` upper directory carries the `user.overlay.opaque=y` or
/// `trusted.overlay.opaque=y` xattr (set when a directory is removed and recreated inside the
/// mount).
#[cfg(target_os = "linux")]
pub(crate) fn is_overlay_opaque_dir(path: &Path) -> bool {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    unsafe extern "C" {
        fn lgetxattr(
            path: *const std::ffi::c_char,
            name: *const std::ffi::c_char,
            value: *mut std::ffi::c_void,
            size: usize,
        ) -> isize;
    }

    let Ok(c_path) = CString::new(path.as_os_str().as_bytes()) else {
        return false;
    };
    for attr in [b"user.overlay.opaque\0".as_slice(), b"trusted.overlay.opaque\0".as_slice()] {
        let mut buf = [0u8; 8];
        let n = unsafe {
            lgetxattr(
                c_path.as_ptr(),
                attr.as_ptr().cast(),
                buf.as_mut_ptr().cast(),
                buf.len(),
            )
        };
        if n > 0 && &buf[..n as usize] == b"y" {
            return true;
        }
    }
    false
}

/// Marks a Linux `overlayfs` upper directory opaque (`user.overlay.opaque=y`) so lowerdir
/// entries beneath a replaced whiteout directory stay hidden.
#[cfg(target_os = "linux")]
pub(crate) fn set_overlay_opaque_dir(path: &Path) -> std::io::Result<()> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    unsafe extern "C" {
        fn lsetxattr(
            path: *const std::ffi::c_char,
            name: *const std::ffi::c_char,
            value: *const std::ffi::c_void,
            size: usize,
            flags: std::ffi::c_int,
        ) -> std::ffi::c_int;
    }

    let c_path = CString::new(path.as_os_str().as_bytes())
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "NUL in path"))?;
    let rc = unsafe {
        lsetxattr(
            c_path.as_ptr(),
            c"user.overlay.opaque".as_ptr(),
            b"y".as_ptr().cast(),
            1,
            0,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(target_os = "linux")]
fn collect_overlay_changes(
    repo_root: &Path,
    upper_dir: &Path,
    gitignore: Option<&Gitignore>,
) -> Result<Vec<RawFileChange>, WorkspaceError> {
    let mut out = Vec::new();
    let mut seen_paths = BTreeSet::new();
    walk_overlay_upper(
        repo_root,
        upper_dir,
        Path::new(""),
        gitignore,
        &mut seen_paths,
        &mut out,
    )?;
    out.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
    Ok(out)
}

#[cfg(target_os = "linux")]
fn collect_lower_files_deleted_by_opaque_dir(
    repo_root: &Path,
    upper_dir: &Path,
    rel_dir: &Path,
    gitignore: Option<&Gitignore>,
    seen_paths: &mut BTreeSet<String>,
    out: &mut Vec<RawFileChange>,
) -> Result<(), WorkspaceError> {
    let lower_dir = repo_root.join(rel_dir);
    let Ok(entries) = fs::read_dir(&lower_dir) else {
        return Ok(());
    };
    for entry in entries {
        let entry = entry?;
        let name = entry.file_name();
        let rel = rel_dir.join(&name);
        let lower_path = entry.path();
        let meta = fs::symlink_metadata(&lower_path)?;
        if meta.is_dir() {
            if is_ignored_rel(repo_root, &rel, true, gitignore) {
                continue;
            }
            collect_lower_files_deleted_by_opaque_dir(
                repo_root, upper_dir, &rel, gitignore, seen_paths, out,
            )?;
        } else if meta.is_file() || meta.file_type().is_symlink() {
            if is_ignored_rel(repo_root, &rel, false, gitignore) {
                continue;
            }
            let rel_str = rel.to_string_lossy().replace('\\', "/");
            let upper_path = upper_dir.join(&rel);
            let recreated_as_entry = fs::symlink_metadata(&upper_path).is_ok_and(|m| {
                (m.is_file() || m.file_type().is_symlink()) && !is_overlay_whiteout(&upper_path)
            });
            if !recreated_as_entry && seen_paths.insert(rel_str.clone()) {
                let before = read_entry_state(&lower_path, &meta);
                out.push(RawFileChange {
                    rel_path: rel_str,
                    before,
                    after: None,
                });
            }
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn walk_overlay_upper(
    repo_root: &Path,
    upper_dir: &Path,
    rel_dir: &Path,
    gitignore: Option<&Gitignore>,
    seen_paths: &mut BTreeSet<String>,
    out: &mut Vec<RawFileChange>,
) -> Result<(), WorkspaceError> {
    let dir = upper_dir.join(rel_dir);
    let Ok(entries) = fs::read_dir(&dir) else {
        return Ok(());
    };
    for entry in entries {
        let entry = entry?;
        let name = entry.file_name();
        let rel = if rel_dir.as_os_str().is_empty() {
            PathBuf::from(&name)
        } else {
            rel_dir.join(&name)
        };
        let upper_path = entry.path();
        if is_overlay_whiteout(&upper_path) {
            let lower_path = repo_root.join(&rel);
            let Ok(lower_meta) = fs::symlink_metadata(&lower_path) else {
                continue;
            };
            if lower_meta.is_dir() {
                if is_ignored_rel(repo_root, &rel, true, gitignore) {
                    continue;
                }
                collect_lower_files_deleted_by_opaque_dir(
                    repo_root, upper_dir, &rel, gitignore, seen_paths, out,
                )?;
            } else if lower_meta.is_file() || lower_meta.file_type().is_symlink() {
                if is_ignored_rel(repo_root, &rel, false, gitignore) {
                    continue;
                }
                let rel_str = rel.to_string_lossy().replace('\\', "/");
                if seen_paths.insert(rel_str.clone()) {
                    let before = read_entry_state(&lower_path, &lower_meta);
                    out.push(RawFileChange {
                        rel_path: rel_str,
                        before,
                        after: None,
                    });
                }
            }
            continue;
        }
        let meta = fs::symlink_metadata(&upper_path)?;
        if meta.is_dir() {
            if is_ignored_rel(repo_root, &rel, true, gitignore) {
                continue;
            }
            if is_overlay_opaque_dir(&upper_path) {
                collect_lower_files_deleted_by_opaque_dir(
                    repo_root, upper_dir, &rel, gitignore, seen_paths, out,
                )?;
            }
            walk_overlay_upper(repo_root, upper_dir, &rel, gitignore, seen_paths, out)?;
        } else if meta.file_type().is_symlink() {
            if is_ignored_rel(repo_root, &rel, false, gitignore) {
                continue;
            }
            let after = RawEntryState::Symlink(fs::read_link(&upper_path)?);
            let lower_path = repo_root.join(&rel);
            let before = read_path_entry_state(&lower_path);
            if before.as_ref() != Some(&after) {
                let rel_str = rel.to_string_lossy().replace('\\', "/");
                if seen_paths.insert(rel_str.clone()) {
                    out.push(RawFileChange {
                        rel_path: rel_str,
                        before,
                        after: Some(after),
                    });
                }
            }
        } else if meta.is_file() {
            if is_ignored_rel(repo_root, &rel, false, gitignore) {
                continue;
            }
            let after = RawEntryState::File(fs::read(&upper_path)?);
            let lower_path = repo_root.join(&rel);
            let before = read_path_entry_state(&lower_path);
            if before.as_ref() != Some(&after) {
                let rel_str = rel.to_string_lossy().replace('\\', "/");
                if seen_paths.insert(rel_str.clone()) {
                    out.push(RawFileChange {
                        rel_path: rel_str,
                        before,
                        after: Some(after),
                    });
                }
            }
        }
    }
    Ok(())
}

#[cfg(unix)]
fn unix_file_mode(path: &Path) -> Option<u32> {
    use std::os::unix::fs::PermissionsExt;
    fs::symlink_metadata(path)
        .ok()
        .filter(|m| m.is_file())
        .map(|m| m.permissions().mode() & 0o7777)
}

#[cfg(not(unix))]
fn unix_file_mode(_path: &Path) -> Option<u32> {
    None
}

fn atomic_write_bytes_with_mode(path: &Path, bytes: &[u8], mode: Option<u32>) -> io::Result<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let seq = WORKSPACE_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(
        ".flare-code-promote-{}-{seq}.tmp",
        std::process::id()
    ));
    fs::write(&tmp, bytes)?;
    #[cfg(unix)]
    if let Some(mode) = mode {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(mode));
    }
    #[cfg(not(unix))]
    let _ = mode;
    fs::rename(&tmp, path).inspect_err(|_| {
        let _ = fs::remove_file(&tmp);
    })
}

fn atomic_write_symlink(path: &Path, target: &Path) -> io::Result<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let seq = WORKSPACE_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(
        ".flare-code-promote-link-{}-{seq}.tmp",
        std::process::id()
    ));
    #[cfg(unix)]
    std::os::unix::fs::symlink(target, &tmp)?;
    fs::rename(&tmp, path).inspect_err(|_| {
        let _ = fs::remove_file(&tmp);
    })
}

fn apply_entry_state(
    dest: &Path,
    state: Option<&RawEntryState>,
    mode: Option<u32>,
) -> io::Result<()> {
    match state {
        Some(RawEntryState::File(bytes)) => {
            if let Some(parent) = dest.parent() {
                fs::create_dir_all(parent)?;
            }
            if fs::symlink_metadata(dest).is_ok_and(|m| m.is_dir()) {
                fs::remove_dir_all(dest)?;
            }
            atomic_write_bytes_with_mode(dest, bytes, mode)
        }
        Some(RawEntryState::Symlink(target)) => {
            if let Some(parent) = dest.parent() {
                fs::create_dir_all(parent)?;
            }
            if fs::symlink_metadata(dest).is_ok_and(|m| m.is_dir()) {
                fs::remove_dir_all(dest)?;
            }
            atomic_write_symlink(dest, target)
        }
        None => {
            if let Ok(meta) = fs::symlink_metadata(dest) {
                if meta.is_dir() {
                    let _ = fs::remove_dir_all(dest);
                } else {
                    let _ = fs::remove_file(dest);
                }
            }
            Ok(())
        }
    }
}

fn atomic_copy_file_preserving_mode(src: &Path, dest: &Path) -> io::Result<()> {
    let parent = dest.parent().unwrap_or_else(|| Path::new("."));
    let seq = WORKSPACE_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(
        ".flare-code-promote-{}-{seq}.tmp",
        std::process::id()
    ));
    fs::copy(src, &tmp)?;
    #[cfg(unix)]
    if let Some(mode) = unix_file_mode(src) {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(mode));
    }
    fs::rename(&tmp, dest).inspect_err(|_| {
        let _ = fs::remove_file(&tmp);
    })
}

fn overlay_has_git_mutations(upper_dir: &Path) -> bool {
    let upper_git = upper_dir.join(".git");
    fs::symlink_metadata(&upper_git).is_ok() && !is_overlay_whiteout(&upper_git)
}

/// Applies the entire accepted CoW overlay `upper_dir` into `repo_root` as-is (working-tree
/// files, `.gitignore`d files, `.git/`, symlinks, empty directories, whiteout deletions, opaque
/// directories, and Unix permissions).
///
/// Safety guards at the root `.git` entry:
/// - Refuses to delete an existing host `.git` via a top-level whiteout.
/// - Skips `.git` promotion when `repo_root/.git` is a git worktree pointer file (`gitdir: ...`)
///   so worktree pointers are never overwritten.
///
/// Returns `Ok(true)` if `.git/` was created or updated.
#[cfg(target_os = "linux")]
fn apply_accepted_overlay(repo_root: &Path, upper_dir: &Path) -> Result<bool, WorkspaceError> {
    let mut git_promoted = false;
    apply_overlay_subtree(upper_dir, repo_root, true, &mut git_promoted)?;
    Ok(git_promoted)
}

#[cfg(target_os = "linux")]
fn apply_overlay_subtree(
    upper_dir: &Path,
    dest_dir: &Path,
    is_repo_root: bool,
    git_promoted: &mut bool,
) -> Result<(), WorkspaceError> {
    fs::create_dir_all(dest_dir)?;
    if is_overlay_opaque_dir(upper_dir)
        && let Ok(existing) = fs::read_dir(dest_dir)
    {
        for entry in existing.flatten() {
            let name = entry.file_name();
            if is_repo_root && name == ".git" {
                continue;
            }
            let upper_child = upper_dir.join(&name);
            if fs::symlink_metadata(&upper_child).is_err() || is_overlay_whiteout(&upper_child) {
                let p = entry.path();
                if entry.file_type().is_ok_and(|ft| ft.is_dir()) {
                    let _ = fs::remove_dir_all(&p);
                } else {
                    let _ = fs::remove_file(&p);
                }
            }
        }
    }

    let entries = fs::read_dir(upper_dir)?;
    for entry in entries {
        let entry = entry?;
        let name = entry.file_name();
        let upper_path = entry.path();
        let dest_path = dest_dir.join(&name);
        let is_root_git = is_repo_root && name == ".git";

        if is_overlay_whiteout(&upper_path) {
            if is_root_git {
                // Never delete an existing host `.git` via overlay whiteout.
                continue;
            }
            if let Ok(dest_meta) = fs::symlink_metadata(&dest_path) {
                if dest_meta.is_dir() {
                    let _ = fs::remove_dir_all(&dest_path);
                } else {
                    let _ = fs::remove_file(&dest_path);
                }
            }
            continue;
        }

        let meta = fs::symlink_metadata(&upper_path)?;
        if meta.is_dir() {
            if is_root_git {
                if let Ok(dest_meta) = fs::symlink_metadata(&dest_path)
                    && !dest_meta.is_dir()
                {
                    // Git worktree pointer file (`gitdir: ...`): do not overwrite it.
                    continue;
                }
                *git_promoted = true;
            } else if let Ok(dest_meta) = fs::symlink_metadata(&dest_path)
                && !dest_meta.is_dir()
            {
                let _ = fs::remove_file(&dest_path);
            }
            apply_overlay_subtree(&upper_path, &dest_path, false, git_promoted)?;
        } else if meta.file_type().is_symlink() {
            if is_root_git {
                continue;
            }
            let target = fs::read_link(&upper_path)?;
            if let Ok(dest_meta) = fs::symlink_metadata(&dest_path) {
                if dest_meta.is_dir() {
                    let _ = fs::remove_dir_all(&dest_path);
                } else {
                    let _ = fs::remove_file(&dest_path);
                }
            }
            #[cfg(unix)]
            std::os::unix::fs::symlink(&target, &dest_path)?;
        } else if meta.is_file() {
            if is_root_git {
                continue;
            }
            if let Ok(dest_meta) = fs::symlink_metadata(&dest_path)
                && dest_meta.is_dir()
            {
                let _ = fs::remove_dir_all(&dest_path);
            }
            if let Some(parent) = dest_path.parent() {
                fs::create_dir_all(parent)?;
            }
            atomic_copy_file_preserving_mode(&upper_path, &dest_path)?;
        }
    }
    Ok(())
}

fn format_bytes_diff(rel_path: &str, before: &[u8], after: &[u8]) -> (String, usize, usize) {
    match (std::str::from_utf8(before), std::str::from_utf8(after)) {
        (Ok(b_text), Ok(a_text)) => {
            let (diff, added, removed, _, _) = build_unified_diff(rel_path, b_text, a_text);
            (diff, added, removed)
        }
        _ => (
            format!(
                "--- a/{rel_path}\n+++ b/{rel_path}\n@@ binary ({} B -> {} B) @@\n",
                before.len(),
                after.len()
            ),
            0,
            0,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::{AllowAllAuthorizer, ShellStreamHooks};
    use tempfile::TempDir;

    fn init_git_repo(dir: &Path) {
        let run = |args: &[&str]| {
            let out = Command::new("git")
                .arg("-C")
                .arg(dir)
                .args(args)
                .output()
                .expect("run git");
            assert!(
                out.status.success(),
                "git {:?} failed: {}",
                args,
                String::from_utf8_lossy(&out.stderr)
            );
        };
        run(&["init", "-q"]);
        run(&["config", "user.name", "Test"]);
        run(&["config", "user.email", "test@example.com"]);
        fs::write(dir.join("lib.rs"), "pub fn val() -> i32 { 1 }\n").unwrap();
        fs::write(dir.join("keep.txt"), "keep\n").unwrap();
        run(&["add", "-A"]);
        run(&["commit", "-q", "-m", "init"]);
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn merge_workspaces_handles_disjoint_clean_3way_overlapping_conflicts_and_modify_delete() {
        let repo = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        init_git_repo(repo.path());
        if let Err(reason) = OverlayfsBackend::is_available_for(repo.path()) {
            eprintln!("skipping overlayfs test: {reason}");
            return;
        }
        fs::write(
            repo.path().join("shared.rs"),
            "fn top() -> i32 { 1 }\n\nfn mid() -> i32 { 2 }\n\nfn bot() -> i32 { 3 }\n",
        )
        .unwrap();
        fs::write(repo.path().join("clash.rs"), "pub const X: i32 = 1;\n").unwrap();
        fs::write(repo.path().join("moddel.txt"), "initial\n").unwrap();

        let backend = OverlayfsBackend;
        let w1 = backend.create_branch(repo.path(), 0).unwrap();
        let w2 = backend.create_branch(repo.path(), 1).unwrap();
        let mut e1 = w1.tool_executor(logs.path().to_path_buf());
        let mut e2 = w2.tool_executor(logs.path().to_path_buf());

        // 1. Disjoint files: w1 writes a.txt, w2 writes b.txt.
        assert!(!e1.write("a.txt", "from-1\n", &AllowAllAuthorizer).await.is_error);
        assert!(!e2.write("b.txt", "from-2\n", &AllowAllAuthorizer).await.is_error);

        // 2. Clean 3-way same-file merge: w1 edits top(), w2 edits bot().
        assert!(
            !e1.edit("shared.rs", "fn top() -> i32 { 1 }", "fn top() -> i32 { 10 }", &AllowAllAuthorizer)
                .await
                .is_error
        );
        assert!(
            !e2.edit("shared.rs", "fn bot() -> i32 { 3 }", "fn bot() -> i32 { 30 }", &AllowAllAuthorizer)
                .await
                .is_error
        );

        // 3. Overlapping same-line conflict on clash.rs.
        assert!(
            !e1.edit("clash.rs", "1", "100", &AllowAllAuthorizer).await.is_error
        );
        assert!(
            !e2.edit("clash.rs", "1", "200", &AllowAllAuthorizer).await.is_error
        );

        // 4. Modify-vs-delete on moddel.txt: w1 edits, w2 deletes.
        assert!(
            !e1.edit("moddel.txt", "initial", "kept-by-w1", &AllowAllAuthorizer)
                .await
                .is_error
        );
        assert!(
            !e2.shell(
                "rm-moddel",
                "rm moddel.txt",
                None,
                Some(15),
                &AllowAllAuthorizer,
                ShellStreamHooks::default(),
            )
            .await
            .is_error
        );

        let merged = merge_workspaces_into_repo(
            repo.path(),
            &[("task 1".to_owned(), &w1), ("task 2".to_owned(), &w2)],
            false,
        )
        .unwrap();

        assert_eq!(fs::read_to_string(repo.path().join("a.txt")).unwrap(), "from-1\n");
        assert_eq!(fs::read_to_string(repo.path().join("b.txt")).unwrap(), "from-2\n");
        assert_eq!(
            fs::read_to_string(repo.path().join("shared.rs")).unwrap(),
            "fn top() -> i32 { 10 }\n\nfn mid() -> i32 { 2 }\n\nfn bot() -> i32 { 30 }\n"
        );

        let clash_text = fs::read_to_string(repo.path().join("clash.rs")).unwrap();
        assert!(clash_text.contains("<<<<<<< task 1"));
        assert!(clash_text.contains("pub const X: i32 = 100;"));
        assert!(clash_text.contains("======="));
        assert!(clash_text.contains("pub const X: i32 = 200;"));
        assert!(clash_text.contains(">>>>>>> task 2"));

        assert_eq!(
            fs::read_to_string(repo.path().join("moddel.txt")).unwrap(),
            "kept-by-w1\n"
        );

        let conflict_paths: Vec<&str> = merged.conflicts.iter().map(|c| c.rel_path.as_str()).collect();
        assert_eq!(conflict_paths, vec!["clash.rs", "moddel.txt"]);
        assert_eq!(merged.conflicts[0].conflict_spans.len(), 1);
        assert_eq!(merged.conflicts[0].conflict_spans[0].start_line, 1);
        assert_eq!(merged.conflicts[0].conflict_spans[0].end_line, 5);
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn overlayfs_backend_isolates_edits_shell_and_opaque_dir_recreate() {
        let repo = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        init_git_repo(repo.path());
        fs::create_dir_all(repo.path().join("sub")).unwrap();
        fs::write(repo.path().join("sub/.gitignore"), "*.tmp\n").unwrap();
        fs::write(repo.path().join("sub/old.txt"), "old\n").unwrap();

        if let Err(reason) = OverlayfsBackend::is_available_for(repo.path()) {
            eprintln!("skipping overlayfs test: unprivileged userns overlayfs unavailable: {reason}");
            return;
        }

        let backend = OverlayfsBackend;
        let b0 = backend.create_branch(repo.path(), 0).unwrap();
        let b1 = backend.create_branch(repo.path(), 1).unwrap();
        assert_eq!(b0.backend_kind(), BackendKind::Overlayfs);

        let mut e0 = b0.tool_executor(logs.path().to_path_buf());
        let mut e1 = b1.tool_executor(logs.path().to_path_buf());

        let ed0 = e0.edit("lib.rs", "1", "77", &AllowAllAuthorizer).await;
        assert!(!ed0.is_error, "{}", ed0.content);

        // Delete and recreate `sub/` inside overlayfs (triggers user.overlay.opaque=y), write
        // an ignored `sub/skip.tmp` that nested `.gitignore` must exclude, AND attempt an
        // absolute-path write directly to `repo_root` to verify `mount --bind` blocks escape.
        let canonical_repo = fs::canonicalize(repo.path()).unwrap();
        let abs_cmd = format!(
            "pwd && cat lib.rs && echo from-sh > extra.txt && echo blocked > '{0}/abs_escape.txt' && rm keep.txt && rm -rf sub && mkdir sub && echo fresh > sub/fresh.txt && echo ignored > sub/skip.tmp",
            canonical_repo.display()
        );
        let sh0 = e0
            .shell(
                "ov-sh-0",
                &abs_cmd,
                None,
                Some(15),
                &AllowAllAuthorizer,
                ShellStreamHooks::default(),
            )
            .await;
        assert!(!sh0.is_error, "{}", sh0.content);
        assert!(sh0.content.contains("77"), "{}", sh0.content);
        assert!(
            sh0.content.contains(&canonical_repo.display().to_string()),
            "pwd inside bind-mounted overlay should report canonical repo path: {}",
            sh0.content
        );

        let r1 = e1.read("lib.rs", None, None, &AllowAllAuthorizer).await;
        assert!(r1.content.contains("1"), "{}", r1.content);
        assert!(repo.path().join("keep.txt").is_file());
        assert!(repo.path().join("sub/old.txt").is_file());
        assert!(!repo.path().join("extra.txt").exists());
        assert!(
            !repo.path().join("abs_escape.txt").exists(),
            "absolute-path write inside overlay shell must not leak to live repo"
        );

        let d0 = b0.diff().unwrap();
        let rels: Vec<&str> = d0.files.iter().map(|f| f.rel_path.as_str()).collect();
        assert!(rels.contains(&"extra.txt"));
        assert!(rels.contains(&"abs_escape.txt"));
        assert!(rels.contains(&"keep.txt"));
        assert!(rels.contains(&"lib.rs"));
        assert!(rels.contains(&"sub/old.txt"), "opaque dir delete must record sub/old.txt deletion: {rels:?}");
        assert!(rels.contains(&"sub/fresh.txt"));
        assert!(!rels.contains(&"sub/skip.tmp"), "nested .gitignore must exclude sub/skip.tmp: {rels:?}");

        b0.promote_to_repo().unwrap();
        drop(b0);
        drop(b1);

        assert_eq!(
            fs::read_to_string(repo.path().join("lib.rs")).unwrap(),
            "pub fn val() -> i32 { 77 }\n"
        );
        assert_eq!(
            fs::read_to_string(repo.path().join("extra.txt")).unwrap(),
            "from-sh\n"
        );
        assert_eq!(
            fs::read_to_string(repo.path().join("abs_escape.txt")).unwrap(),
            "blocked\n"
        );
        assert!(!repo.path().join("keep.txt").exists());
        assert!(!repo.path().join("sub/old.txt").exists());
        assert_eq!(
            fs::read_to_string(repo.path().join("sub/fresh.txt")).unwrap(),
            "fresh\n"
        );
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn readonly_explore_executor_blocks_source_writes_while_allowing_target_overlay() {
        let repo = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        init_git_repo(repo.path());
        fs::create_dir_all(repo.path().join("target")).unwrap();
        fs::write(repo.path().join("target/cached.bin"), "cached\n").unwrap();

        if let Err(reason) = OverlayfsBackend::is_available_for(repo.path()) {
            eprintln!("skipping overlayfs test: unprivileged userns overlayfs unavailable: {reason}");
            return;
        }

        let backend = OverlayfsBackend;
        let ws = backend.create_branch(repo.path(), 0).unwrap();
        let mut exec = ws.tool_executor_readonly(logs.path().to_path_buf());

        let write_src = exec
            .shell(
                "ro-src-write",
                "echo bad > src_mutated.rs",
                None,
                Some(15),
                &AllowAllAuthorizer,
                ShellStreamHooks::default(),
            )
            .await;
        assert!(
            write_src.is_error,
            "source-tree writes in read-only scout must fail: {}",
            write_src.content
        );
        assert!(
            write_src.content.contains("Read-only file system"),
            "expected EROFS in shell output: {}",
            write_src.content
        );

        let write_target = exec
            .shell(
                "ro-target-write",
                "cat lib.rs && cat target/cached.bin && echo built > target/out.bin && cat target/out.bin",
                None,
                Some(15),
                &AllowAllAuthorizer,
                ShellStreamHooks::default(),
            )
            .await;
        assert!(
            !write_target.is_error,
            "target/ overlay must stay writable for test builds inside read-only scout: {}",
            write_target.content
        );
        assert!(write_target.content.contains("built"));
        assert!(!repo.path().join("src_mutated.rs").exists());
        assert!(!repo.path().join("target/out.bin").exists());
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn back_to_back_overlay_shells_and_post_timeout_recovery_avoid_ebusy() {
        let repo = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        init_git_repo(repo.path());
        fs::create_dir_all(repo.path().join("target")).unwrap();

        if let Err(reason) = OverlayfsBackend::is_available_for(repo.path()) {
            eprintln!("skipping overlayfs test: unprivileged userns overlayfs unavailable: {reason}");
            return;
        }

        let backend = OverlayfsBackend;
        let ws = backend.create_branch(repo.path(), 0).unwrap();
        let mut rw = ws.tool_executor(logs.path().to_path_buf());

        // Tight pipelined shells + timeout kill must never flake with overlay mount exit code 32.
        for i in 0..8 {
            let out = rw
                .shell(
                    &format!("rw-seq-{i}"),
                    &format!("echo run-{i} > scratch-{i}.txt && cat scratch-{i}.txt | head -n 1"),
                    None,
                    Some(15),
                    &AllowAllAuthorizer,
                    ShellStreamHooks::default(),
                )
                .await;
            assert!(
                !out.is_error,
                "tight back-to-back rw shell {i} failed: {}",
                out.content
            );
            assert!(out.content.contains(&format!("run-{i}")));
        }

        let timed = rw
            .shell(
                "rw-timeout",
                "sleep 30",
                None,
                Some(1),
                &AllowAllAuthorizer,
                ShellStreamHooks::default(),
            )
            .await;
        assert!(timed.is_error && timed.content.contains("timed out"));

        let after_timeout = rw
            .shell(
                "rw-after-timeout",
                "echo recovered > recovered.txt && cat recovered.txt",
                None,
                Some(15),
                &AllowAllAuthorizer,
                ShellStreamHooks::default(),
            )
            .await;
        assert!(
            !after_timeout.is_error,
            "overlay shell immediately after timeout kill failed: {}",
            after_timeout.content
        );
        assert!(after_timeout.content.contains("recovered"));

        let ro_ws = backend.create_branch(repo.path(), 1).unwrap();
        let mut ro = ro_ws.tool_executor_readonly(logs.path().to_path_buf());
        for i in 0..8 {
            let out = ro
                .shell(
                    &format!("ro-seq-{i}"),
                    &format!("echo build-{i} > target/b-{i}.txt && cat target/b-{i}.txt | head -n 1"),
                    None,
                    Some(15),
                    &AllowAllAuthorizer,
                    ShellStreamHooks::default(),
                )
                .await;
            assert!(
                !out.is_error,
                "tight back-to-back ro target shell {i} failed: {}",
                out.content
            );
            assert!(out.content.contains(&format!("build-{i}")));
        }
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn single_worker_accepts_cow_worktree_as_is_including_git_ignored_files_symlinks_and_modes()
    {
        use std::os::unix::fs::PermissionsExt;

        let repo = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::write(repo.path().join(".gitignore"), ".env.local\ndist/\n").unwrap();
        fs::write(repo.path().join("app.txt"), "v1\n").unwrap();

        if let Err(reason) = OverlayfsBackend::is_available_for(repo.path()) {
            eprintln!("skipping overlayfs test: unprivileged userns overlayfs unavailable: {reason}");
            return;
        }

        let backend = OverlayfsBackend;
        let ws = backend.create_branch(repo.path(), 0).unwrap();
        let mut exec = ws.tool_executor(logs.path().to_path_buf());

        let cmd = "\
            git init -q && \
            git config user.email test@example.com && \
            git config user.name Tester && \
            echo 'v2' > app.txt && \
            echo 'SECRET=1' > .env.local && \
            mkdir -p dist empty_dir && \
            echo 'bundle' > dist/app.bundle.js && \
            printf '#!/bin/sh\\necho hi\\n' > run.sh && \
            chmod +x run.sh && \
            ln -s app.txt app_link.txt && \
            git add .gitignore app.txt run.sh app_link.txt && \
            git commit -q -m 'initial commit'\
        ";
        let sh = exec
            .shell(
                "git-init",
                cmd,
                None,
                Some(30),
                &AllowAllAuthorizer,
                ShellStreamHooks::default(),
            )
            .await;
        assert!(!sh.is_error, "overlay shell failed: {}", sh.content);

        // Before promotion, host has no `.git/`, no `.env.local`, no `dist/`.
        assert!(!repo.path().join(".git").exists());
        assert!(!repo.path().join(".env.local").exists());
        assert!(!repo.path().join("dist/app.bundle.js").exists());

        // 1. Default (`persist_all = false`) commits only eligible non-ignored source files
        //    (preserving executable bits) and warns that `.git/` changes were skipped.
        let source_only =
            merge_workspaces_into_repo(repo.path(), &[("worker-1".into(), &ws)], false).unwrap();
        assert!(!source_only.git_promoted);
        assert!(
            source_only
                .git_discarded_warning
                .as_deref()
                .is_some_and(|w| w.contains("\"persist_all\": true"))
        );
        assert_eq!(fs::read_to_string(repo.path().join("app.txt")).unwrap(), "v2\n");
        let run_mode = fs::metadata(repo.path().join("run.sh"))
            .unwrap()
            .permissions()
            .mode();
        assert_ne!(run_mode & 0o111, 0, "run.sh executable bit must be preserved even with persist_all=false");
        assert!(!repo.path().join(".git").exists());
        assert!(!repo.path().join(".env.local").exists());
        assert!(!repo.path().join("dist/app.bundle.js").exists());

        // 2. Explicit `persist_all = true` on a single worker applies the CoW worktree as-is.
        let merged =
            merge_workspaces_into_repo(repo.path(), &[("worker-1".into(), &ws)], true).unwrap();
        drop(ws);

        assert!(merged.git_promoted);
        assert!(merged.git_discarded_warning.is_none());
        // Diff stays clean (gitignored files & `.git/` stay out of the text diff).
        assert!(!merged.diff.files.iter().any(|f| f.rel_path.starts_with(".git")));
        assert!(!merged.diff.files.iter().any(|f| f.rel_path == ".env.local"));

        // Accepted worktree landed as-is on disk!
        assert!(repo.path().join(".git").is_dir());
        assert_eq!(
            fs::read_to_string(repo.path().join(".env.local")).unwrap(),
            "SECRET=1\n"
        );
        assert_eq!(
            fs::read_to_string(repo.path().join("dist/app.bundle.js")).unwrap(),
            "bundle\n"
        );
        assert!(repo.path().join("empty_dir").is_dir());
        assert_eq!(
            fs::read_link(repo.path().join("app_link.txt")).unwrap(),
            PathBuf::from("app.txt")
        );
        let mode = fs::metadata(repo.path().join("run.sh"))
            .unwrap()
            .permissions()
            .mode();
        assert_ne!(mode & 0o111, 0, "run.sh executable bit must be preserved");

        // Real git repo on host has the commit and a clean working tree.
        let log_out = Command::new("git")
            .args(["log", "-1", "--pretty=%s"])
            .current_dir(repo.path())
            .output()
            .unwrap();
        assert!(log_out.status.success());
        assert_eq!(
            String::from_utf8_lossy(&log_out.stdout).trim(),
            "initial commit"
        );
        let status_out = Command::new("git")
            .args(["status", "--porcelain"])
            .current_dir(repo.path())
            .output()
            .unwrap();
        assert!(status_out.status.success());
        assert!(
            String::from_utf8_lossy(&status_out.stdout).trim().is_empty(),
            "host git tree should be clean: {}",
            String::from_utf8_lossy(&status_out.stdout)
        );

        // 3. Parallel 2-worker merge rejects `persist_all = true`, and with `persist_all = false`
        //    merges eligible files while warning about skipped `.git/` changes.
        let w1 = backend.create_branch(repo.path(), 1).unwrap();
        let w2 = backend.create_branch(repo.path(), 2).unwrap();
        let mut e1 = w1.tool_executor(logs.path().to_path_buf());
        let mut e2 = w2.tool_executor(logs.path().to_path_buf());
        let _ = e1
            .shell(
                "w1-commit",
                "echo one > one.txt && git add one.txt && git commit -q -m 'from w1'",
                None,
                Some(30),
                &AllowAllAuthorizer,
                ShellStreamHooks::default(),
            )
            .await;
        assert!(!e2.write("two.txt", "two\n", &AllowAllAuthorizer).await.is_error);

        let rejected = merge_workspaces_into_repo(
            repo.path(),
            &[("worker-1".into(), &w1), ("worker-2".into(), &w2)],
            true,
        );
        assert!(
            rejected.is_err(),
            "persist_all=true must error when merging multiple workspaces"
        );

        let parallel = merge_workspaces_into_repo(
            repo.path(),
            &[("worker-1".into(), &w1), ("worker-2".into(), &w2)],
            false,
        )
        .unwrap();
        drop(w1);
        drop(w2);
        assert!(!parallel.git_promoted);
        assert!(
            parallel
                .git_discarded_warning
                .as_deref()
                .is_some_and(|w| w.contains("worker-1") && w.contains("\"persist_all\": true"))
        );
        assert!(repo.path().join("one.txt").is_file());
        assert!(repo.path().join("two.txt").is_file());
    }

    #[test]
    fn fallback_three_way_merge_preserves_newlines_and_merges_disjoint_hunks() {
        // Non-overlapping hunks relative to base merge cleanly without conflict markers and
        // preserve the original absence of a trailing newline.
        let base = "line1\nline2\nline3\nline4";
        let side_a = "LINE1\nline2\nline3\nline4";
        let side_b = "line1\nline2\nline3\nLINE4";
        let (merged, conflict) = fallback_three_way_merge("a", side_a, base, "b", side_b);
        assert!(!conflict, "disjoint hunks should merge cleanly: {merged:?}");
        assert_eq!(merged, "LINE1\nline2\nline3\nLINE4");

        // Trailing-newline-only difference against a changed base must not emit an empty conflict.
        let (nl_merged, nl_conflict) =
            fallback_three_way_merge("a", "foo\n", "bar", "b", "foo");
        assert!(nl_conflict);
        assert!(
            nl_merged.contains("<<<<<<< a\nfoo\n=======\nfoo\n>>>>>>> b\n"),
            "expected non-empty conflict block for trailing-newline diff: {nl_merged:?}"
        );
        assert!(!nl_merged.contains("<<<<<<< a\n=======\n"));

        // Identical changes on both sides preserve exact trailing newline absence.
        let (same, same_conflict) =
            fallback_three_way_merge("a", "alpha\nbeta", "alpha\nold", "b", "alpha\nbeta");
        assert!(!same_conflict);
        assert_eq!(same, "alpha\nbeta");
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn default_overlay_promotion_preserves_symlinks_replacements_opaque_dirs_and_conflicts() {
        let repo = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        init_git_repo(repo.path());
        if let Err(reason) = OverlayfsBackend::is_available_for(repo.path()) {
            eprintln!("skipping overlayfs test: {reason}");
            return;
        }
        fs::write(repo.path().join("replace_me.txt"), "regular\n").unwrap();
        std::os::unix::fs::symlink("keep.txt", repo.path().join("to_file.link")).unwrap();
        std::os::unix::fs::symlink("missing_target", repo.path().join("dangling.link")).unwrap();
        fs::create_dir_all(repo.path().join("opaque")).unwrap();
        fs::write(repo.path().join("opaque/swapped.txt"), "old-file\n").unwrap();
        std::os::unix::fs::symlink("keep.txt", repo.path().join("opaque/removed.link")).unwrap();

        let backend = OverlayfsBackend;
        let ws = backend.create_branch(repo.path(), 0).unwrap();
        let mut exec = ws.tool_executor(logs.path().to_path_buf());
        let cmd = "\
            ln -s keep.txt created.link && \
            rm replace_me.txt && ln -s keep.txt replace_me.txt && \
            rm to_file.link && echo now-regular > to_file.link && \
            rm dangling.link && \
            rm -rf opaque && mkdir opaque && ln -s ../keep.txt opaque/swapped.txt\
        ";
        let sh = exec
            .shell(
                "symlink-ops",
                cmd,
                None,
                Some(15),
                &AllowAllAuthorizer,
                ShellStreamHooks::default(),
            )
            .await;
        assert!(!sh.is_error, "overlay shell failed: {}", sh.content);

        let merged =
            merge_workspaces_into_repo(repo.path(), &[("worker-1".into(), &ws)], false).unwrap();
        drop(ws);
        assert!(merged.conflicts.is_empty(), "{:?}", merged.conflicts);

        assert_eq!(
            fs::read_link(repo.path().join("created.link")).unwrap(),
            PathBuf::from("keep.txt")
        );
        assert_eq!(
            fs::read_link(repo.path().join("replace_me.txt")).unwrap(),
            PathBuf::from("keep.txt")
        );
        assert!(
            fs::symlink_metadata(repo.path().join("to_file.link"))
                .unwrap()
                .is_file()
        );
        assert_eq!(
            fs::read_to_string(repo.path().join("to_file.link")).unwrap(),
            "now-regular\n"
        );
        assert!(fs::symlink_metadata(repo.path().join("dangling.link")).is_err());
        assert_eq!(
            fs::read_link(repo.path().join("opaque/swapped.txt")).unwrap(),
            PathBuf::from("../keep.txt")
        );
        assert!(fs::symlink_metadata(repo.path().join("opaque/removed.link")).is_err());

        // Parallel workers creating conflicting symlinks at the same path must surface a conflict.
        let w1 = backend.create_branch(repo.path(), 1).unwrap();
        let w2 = backend.create_branch(repo.path(), 2).unwrap();
        let mut e1 = w1.tool_executor(logs.path().to_path_buf());
        let mut e2 = w2.tool_executor(logs.path().to_path_buf());
        assert!(
            !e1.shell(
                "sym-a",
                "ln -s lib.rs clash.link",
                None,
                Some(15),
                &AllowAllAuthorizer,
                ShellStreamHooks::default(),
            )
            .await
            .is_error
        );
        assert!(
            !e2.shell(
                "sym-b",
                "ln -s keep.txt clash.link",
                None,
                Some(15),
                &AllowAllAuthorizer,
                ShellStreamHooks::default(),
            )
            .await
            .is_error
        );
        let clash = merge_workspaces_into_repo(
            repo.path(),
            &[("worker-a".into(), &w1), ("worker-b".into(), &w2)],
            false,
        )
        .unwrap();
        drop(w1);
        drop(w2);
        assert_eq!(clash.conflicts.len(), 1);
        assert_eq!(clash.conflicts[0].rel_path, "clash.link");
        assert!(clash.conflicts[0].reason.contains("symlink conflict"));
        assert_eq!(
            fs::read_link(repo.path().join("clash.link")).unwrap(),
            PathBuf::from("lib.rs")
        );
    }
}
