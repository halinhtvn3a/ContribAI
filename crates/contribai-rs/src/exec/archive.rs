//! Safe extraction of GitHub tarball snapshots into [`BaseSnapshot`].
//!
//! The archive is untrusted repository content. Extraction never writes to
//! disk and never executes anything: entries are read into memory only after
//! their paths and types pass deterministic checks. Absolute paths, `..`
//! components, symlinks, hardlinks, and non-regular entries are hard errors
//! (fail closed). Size and count caps mark the snapshot `truncated` so the
//! executor blocks instead of validating an incomplete tree.

use std::io::Read;

use flate2::read::GzDecoder;

use crate::core::error::{ContribError, Result};
use crate::core::materialization::{BaseSnapshot, SkipReason, SkippedFile};

/// Maximum bytes fetched per file.
pub const SNAPSHOT_FILE_BYTES: usize = 64 * 1024;
/// Extensions skipped in the snapshot (binary/non-reviewable).
pub const BINARY_EXTENSIONS: &[&str] = &[
    ".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf", ".zip", ".gz", ".tar", ".woff", ".woff2",
    ".ttf", ".eot", ".mp4", ".mp3", ".wasm", ".so", ".dll", ".exe", ".dylib", ".jar", ".class",
    ".o", ".a", ".lockb",
];

/// Deterministic caps applied while extracting a snapshot archive.
#[derive(Debug, Clone)]
pub struct ArchiveLimits {
    /// Maximum files kept in the snapshot.
    pub max_files: usize,
    /// Maximum bytes kept per file.
    pub max_file_bytes: usize,
    /// Maximum total bytes kept across all files.
    pub max_kept_bytes: usize,
    /// Maximum total uncompressed bytes scanned (tar-bomb guard).
    pub max_scanned_bytes: usize,
}

impl Default for ArchiveLimits {
    fn default() -> Self {
        Self {
            max_files: 200,
            max_file_bytes: SNAPSHOT_FILE_BYTES,
            max_kept_bytes: 64 * 1024 * 1024,
            max_scanned_bytes: 256 * 1024 * 1024,
        }
    }
}

/// Extract a gzip-compressed tarball into a [`BaseSnapshot`].
///
/// GitHub archives prefix every entry with `{owner}-{repo}-{sha}/`; the
/// first path component is stripped. Skipped files are accounted with the
/// same reasons as the API snapshot so materialization gaps behave alike.
pub fn extract_base_snapshot(gzip_bytes: &[u8], limits: &ArchiveLimits) -> Result<BaseSnapshot> {
    let mut archive = tar::Archive::new(GzDecoder::new(gzip_bytes));
    let mut files: Vec<(String, Vec<u8>)> = Vec::new();
    let mut skipped: Vec<SkippedFile> = Vec::new();
    let mut truncated = false;
    let mut scanned: usize = 0;
    let mut kept: usize = 0;

    for entry in archive.entries()? {
        let mut entry = entry?;
        let size = entry.header().size()? as usize;
        scanned = scanned.saturating_add(size);
        if scanned > limits.max_scanned_bytes {
            truncated = true;
            skipped.push(SkippedFile {
                path: "<archive>".into(),
                reason: SkipReason::OverLimit,
                size: 0,
            });
            break;
        }

        let raw_path = entry.path()?.to_path_buf();
        if raw_path.is_absolute()
            || raw_path.components().any(|c| {
                matches!(
                    c,
                    std::path::Component::ParentDir
                        | std::path::Component::RootDir
                        | std::path::Component::Prefix(_)
                )
            })
        {
            return Err(ContribError::Sandbox(format!(
                "unsafe tarball path: {}",
                raw_path.display()
            )));
        }
        let entry_type = entry.header().entry_type();
        if entry_type == tar::EntryType::Directory {
            continue;
        }
        if !matches!(
            entry_type,
            tar::EntryType::Regular | tar::EntryType::Continuous
        ) {
            return Err(ContribError::Sandbox(format!(
                "unsafe tarball entry type {entry_type:?} at {}",
                raw_path.display()
            )));
        }
        // Strip the GitHub root directory component; the root entry itself
        // leaves nothing behind.
        let rel: std::path::PathBuf = raw_path.components().skip(1).collect();
        if rel.as_os_str().is_empty() {
            continue;
        }
        let path = rel.to_string_lossy().replace('\\', "/");

        if files.len() >= limits.max_files {
            skipped.push(SkippedFile {
                path,
                reason: SkipReason::OverLimit,
                size: size as i64,
            });
            continue;
        }
        if size > limits.max_file_bytes {
            skipped.push(SkippedFile {
                path,
                reason: SkipReason::Oversized,
                size: size as i64,
            });
            continue;
        }
        let lower = path.to_ascii_lowercase();
        if BINARY_EXTENSIONS.iter().any(|ext| lower.ends_with(ext)) {
            skipped.push(SkippedFile {
                path,
                reason: SkipReason::BinaryExtension,
                size: size as i64,
            });
            continue;
        }
        if kept.saturating_add(size) > limits.max_kept_bytes {
            truncated = true;
            skipped.push(SkippedFile {
                path: "<archive>".into(),
                reason: SkipReason::OverLimit,
                size: 0,
            });
            break;
        }
        let mut buf = Vec::with_capacity(size);
        entry.read_to_end(&mut buf)?;
        kept = kept.saturating_add(buf.len());
        files.push((path, buf));
    }

    Ok(BaseSnapshot {
        files,
        skipped,
        truncated,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::io::Write;

    const ROOT: &str = "octo-repo-0123456789abcdef0123456789abcdef01234567";

    fn gz(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut tar = tar::Builder::new(Vec::new());
        for (path, data) in entries {
            let mut header = tar::Header::new_gnu();
            header.set_size(data.len() as u64);
            header.set_mode(0o644);
            header.set_entry_type(tar::EntryType::Regular);
            tar.append_data(&mut header, format!("{ROOT}/{path}"), &data[..])
                .unwrap();
        }
        let raw = tar.into_inner().unwrap();
        let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(&raw).unwrap();
        enc.finish().unwrap()
    }

    /// Append an entry whose path bypasses tar-rs validation (malicious).
    fn gz_raw_entry(name: &str, kind: tar::EntryType, data: &[u8]) -> Vec<u8> {
        let mut tar = tar::Builder::new(Vec::new());
        let mut header = tar::Header::new_gnu();
        header.set_size(data.len() as u64);
        header.set_mode(0o644);
        header.set_entry_type(kind);
        let name_bytes = name.as_bytes();
        let gnu = header.as_gnu_mut().unwrap();
        gnu.name[..name_bytes.len()].copy_from_slice(name_bytes);
        header.set_cksum();
        tar.append(&header, data).unwrap();
        let raw = tar.into_inner().unwrap();
        let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(&raw).unwrap();
        enc.finish().unwrap()
    }

    fn limits() -> ArchiveLimits {
        ArchiveLimits::default()
    }

    #[test]
    fn extracts_files_and_strips_root_prefix() {
        let archive = gz(&[("src/lib.rs", b"fn main() {}"), ("README.md", b"# hi")]);
        let snap = extract_base_snapshot(&archive, &limits()).unwrap();
        assert!(!snap.truncated);
        assert!(snap.skipped.is_empty());
        assert_eq!(snap.files.len(), 2);
        let lib = snap.files.iter().find(|(p, _)| p == "src/lib.rs").unwrap();
        assert_eq!(lib.1, b"fn main() {}");
        assert!(snap.files.iter().all(|(p, _)| !p.contains(ROOT)));
    }

    #[test]
    fn oversized_file_is_skipped_with_reason() {
        let big = vec![b'x'; SNAPSHOT_FILE_BYTES + 1];
        let archive = gz(&[("big.rs", &big), ("ok.rs", b"small")]);
        let snap = extract_base_snapshot(&archive, &limits()).unwrap();
        assert_eq!(snap.files.len(), 1);
        assert_eq!(snap.skipped.len(), 1);
        assert_eq!(snap.skipped[0].path, "big.rs");
        assert_eq!(snap.skipped[0].reason, SkipReason::Oversized);
        assert_eq!(snap.skipped[0].size, big.len() as i64);
        assert!(!snap.truncated);
    }

    #[test]
    fn binary_extension_is_skipped() {
        let archive = gz(&[("assets/logo.png", b"\x89PNG"), ("a.rs", b"x")]);
        let snap = extract_base_snapshot(&archive, &limits()).unwrap();
        assert_eq!(snap.files.len(), 1);
        assert_eq!(snap.skipped[0].path, "assets/logo.png");
        assert_eq!(snap.skipped[0].reason, SkipReason::BinaryExtension);
    }

    #[test]
    fn file_limit_records_over_limit() {
        let archive = gz(&[("a.rs", b"a"), ("b.rs", b"b"), ("c.rs", b"c")]);
        let mut lim = limits();
        lim.max_files = 2;
        let snap = extract_base_snapshot(&archive, &lim).unwrap();
        assert_eq!(snap.files.len(), 2);
        assert_eq!(snap.skipped.len(), 1);
        assert_eq!(snap.skipped[0].path, "c.rs");
        assert_eq!(snap.skipped[0].reason, SkipReason::OverLimit);
    }

    #[test]
    fn symlink_entry_is_rejected() {
        let archive = gz_raw_entry(
            &format!("{ROOT}/link"),
            tar::EntryType::Symlink,
            b"/etc/passwd",
        );
        assert!(extract_base_snapshot(&archive, &limits()).is_err());
    }

    #[test]
    fn hardlink_entry_is_rejected() {
        let archive = gz_raw_entry(&format!("{ROOT}/link"), tar::EntryType::Link, b"");
        assert!(extract_base_snapshot(&archive, &limits()).is_err());
    }

    #[test]
    fn path_traversal_is_rejected() {
        let archive = gz_raw_entry("../evil.rs", tar::EntryType::Regular, b"pwn");
        assert!(extract_base_snapshot(&archive, &limits()).is_err());
    }

    #[test]
    fn nested_path_traversal_is_rejected() {
        let archive = gz_raw_entry(
            &format!("{ROOT}/src/../../evil.rs"),
            tar::EntryType::Regular,
            b"pwn",
        );
        assert!(extract_base_snapshot(&archive, &limits()).is_err());
    }

    #[test]
    fn absolute_path_is_rejected() {
        let archive = gz_raw_entry("/etc/passwd", tar::EntryType::Regular, b"pwn");
        assert!(extract_base_snapshot(&archive, &limits()).is_err());
    }

    #[test]
    fn scan_cap_marks_truncated() {
        let archive = gz(&[("a.rs", &[b'a'; 8]), ("b.rs", &[b'b'; 8])]);
        let mut lim = limits();
        lim.max_scanned_bytes = 10;
        let snap = extract_base_snapshot(&archive, &lim).unwrap();
        assert!(snap.truncated);
    }

    #[test]
    fn kept_cap_marks_truncated() {
        let archive = gz(&[("a.rs", &[b'a'; 8]), ("b.rs", &[b'b'; 8])]);
        let mut lim = limits();
        lim.max_kept_bytes = 10;
        let snap = extract_base_snapshot(&archive, &lim).unwrap();
        assert!(snap.truncated);
    }

    #[test]
    fn corrupt_gzip_is_error() {
        assert!(extract_base_snapshot(b"not a gzip at all", &limits()).is_err());
    }

    #[test]
    fn empty_archive_yields_empty_snapshot() {
        let archive = gz(&[]);
        let snap = extract_base_snapshot(&archive, &limits()).unwrap();
        assert!(snap.files.is_empty());
        assert!(snap.skipped.is_empty());
        assert!(!snap.truncated);
    }
}
