//! Writing a file without ever leaving a half-written one at its path.

use std::fs::{self, File, OpenOptions};
use std::io::{self, ErrorKind};
use std::path::{Path, PathBuf};

use crate::error::{Error, Result};

/// Error of Windows for a file that is open or mapped, and also for missing rights.
const ACCESS_DENIED: i32 = 5;
/// Error of Windows for a file that is open without sharing the requested access.
const SHARING_VIOLATION: i32 = 32;

/// Create or replace the file at `path` with what `write` produces.
///
/// `write` fills a new file in the same directory, which then takes the place
/// of the old one. A memory map of the old file keeps its content, and an error
/// leaves the old file as it was. A symbolic link stays, and the file it points
/// to is replaced. The new file has the group, the permissions and the access
/// control list of the old one, but not its owner, hard links and other
/// extended attributes. The list is copied only on Linux. On Windows, the new
/// file has the rights that its directory gives to new files.
///
/// `hint` is a sentence for the error if Windows does not replace a file that is in use.
/// It names a solution that applies only to this type of file.
pub fn replace_file(
    path: &Path,
    hint: Option<&str>,
    write: impl FnOnce(&File) -> Result<()>,
) -> Result<()> {
    // Opening the old file refuses a write-protected one, which a rename would replace.
    let old = match OpenOptions::new().write(true).open(path) {
        Ok(file) => Some(file),
        Err(err) if err.kind() == ErrorKind::NotFound => None,
        Err(err) => return Err(not_replaced(err, path, &[SHARING_VIOLATION], hint)),
    };
    if let Some(device) = &old
        && !device.metadata()?.is_file()
    {
        // A pipe or a device takes the bytes; a rename would remove it.
        return write(device);
    }

    let target = resolve_links(path)?;
    let prefix = unfinished_prefix(&target);
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // The process umask applies, as for `File::create`.
        options.mode(if old.is_none() { 0o666 } else { 0o600 });
    }
    // The errors of `tempfile_in` name the unfinished file.
    let new = tempfile::Builder::new()
        .prefix(&prefix)
        .suffix(".tmp")
        .make_in(directory_of(&target), |path| options.open(path))?;
    if let Some(old) = old {
        copy_access(&old, new.as_file())?;
        // `old` is closed here, because Windows does not replace an open file on every drive.
    }
    write(new.as_file())?;
    // A full disk or quota can show up only here, while the old file still exists.
    sync(new.as_file())?;
    // On Windows, `NamedTempFile::persist` refuses a long path and an open file.
    let mut unfinished = new.into_temp_path();
    fs::rename(&unfinished, &target)
        .map_err(|err| not_replaced(err, &target, &[SHARING_VIOLATION, ACCESS_DENIED], hint))?;
    unfinished.disable_cleanup(true);
    Ok(())
}

/// The error for a `target` that stays as it is.
///
/// `codes` are the errors that a file in use causes at this point.
fn not_replaced(error: io::Error, target: &Path, codes: &[i32], hint: Option<&str>) -> Error {
    let refused = error
        .raw_os_error()
        .is_some_and(|code| codes.contains(&code));
    if !(cfg!(windows) && refused && target.exists()) {
        return error.into();
    }
    Error::Io(in_use(&error, hint))
}

/// The text for a file that Windows does not replace, with the solutions.
fn in_use(error: &io::Error, hint: Option<&str>) -> String {
    let rights = match error.raw_os_error() {
        Some(ACCESS_DENIED) => ", or you do not have the rights to replace it",
        _ => "",
    };
    let hint = hint.map_or_else(String::new, |hint| format!(" {hint}"));
    format!(
        "the file is probably in use{rights}. Close the software that uses it, or save under \
         another name.{hint} The old file is unchanged. Windows reports: {error}"
    )
}

/// Write the content of `file` to the disk.
fn sync(file: &File) -> io::Result<()> {
    let synced = file.sync_all();
    #[cfg(target_vendor = "apple")]
    let synced = or_plain_sync(synced, file);
    synced
}

/// Call `fsync` if `synced` says that the drive refuses the sync of `File::sync_all`.
///
/// This is `fcntl(F_FULLFSYNC)` on Apple systems, which many network drives do not have.
#[cfg(any(target_vendor = "apple", all(target_os = "linux", test)))]
fn or_plain_sync(synced: io::Result<()>, file: &File) -> io::Result<()> {
    use rustix::io::Errno;

    match synced.as_ref().map_err(Errno::from_io_error) {
        Err(Some(Errno::NOTSUP | Errno::NOTTY | Errno::INVAL)) => {
            Ok(rustix::io::retry_on_intr(|| rustix::fs::fsync(file))?)
        }
        _ => synced,
    }
}

/// The start of the name of the unfinished file, which tells whose it is.
fn unfinished_prefix(target: &Path) -> String {
    let name = target.file_name().unwrap_or_default().to_string_lossy();
    // File systems limit a name to 255 bytes, and a character takes up to 4.
    format!(".{}.", name.chars().take(60).collect::<String>())
}

/// Give `new` the group, the permissions and the access control list of `old`.
fn copy_access(old: &File, new: &File) -> io::Result<()> {
    let metadata = old.metadata()?;
    #[cfg_attr(not(unix), allow(unused_mut))]
    let mut permissions = metadata.permissions();
    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt, PermissionsExt, fchown};
        let same_group = new.metadata()?.gid() == metadata.gid()
            || fchown(new, None, Some(metadata.gid())).is_ok();
        #[cfg(target_os = "linux")]
        let has_list = copy_access_list(old, new).ok();
        #[cfg(not(target_os = "linux"))]
        let has_list = Some(false);
        permissions.set_mode(safe_mode(permissions.mode(), same_group, has_list));
    }
    // Where this is refused, the file stays with its owner and the copied list.
    let _ = new.set_permissions(permissions);
    Ok(())
}

/// Copy the access control list of `old`, and return whether it has one. If
/// not, remove the one that `new` can have from its directory.
#[cfg(target_os = "linux")]
fn copy_access_list(old: &File, new: &File) -> rustix::io::Result<bool> {
    use rustix::fs::{XattrFlags, fgetxattr, fremovexattr, fsetxattr};
    use rustix::io::Errno;

    const NAME: &str = "system.posix_acl_access";
    // Room for about 500 entries. A longer list is an error like any other.
    let mut list = [0; 4096];
    match fgetxattr(old, NAME, &mut list) {
        Ok(len) => fsetxattr(new, NAME, &list[..len], XattrFlags::empty()).map(|()| true),
        Err(Errno::NODATA | Errno::NOTSUP) => match fremovexattr(new, NAME) {
            Ok(()) | Err(Errno::NODATA | Errno::NOTSUP) => Ok(false),
            Err(error) => Err(error),
        },
        Err(error) => Err(error),
    }
}

/// The mode of the new file, with which nobody but its owner gains a right.
///
/// `has_list` is `None` if the access control list could not be copied.
#[cfg(unix)]
fn safe_mode(mode: u32, same_group: bool, has_list: Option<bool>) -> u32 {
    match (same_group, has_list) {
        (true, Some(_)) => mode,
        // Group and others keep the rights that both had.
        (false, Some(false)) => {
            let shared = (mode >> 3) & mode & 0o7;
            (mode & 0o700) | (shared << 3) | shared
        }
        _ => mode & 0o700,
    }
}

/// The path that `path` leads to through symbolic links, whether or not a file exists there.
fn resolve_links(path: &Path) -> io::Result<PathBuf> {
    match fs::canonicalize(path) {
        Err(err) if err.kind() == ErrorKind::NotFound => match fs::read_link(path) {
            Ok(link) => resolve_links(&directory_of(path).join(link)),
            Err(_) => Ok(path.to_path_buf()),
        },
        resolved => resolved,
    }
}

fn directory_of(path: &Path) -> &Path {
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;

    fn write_text(path: &Path, text: &str) -> Result<()> {
        replace_file(path, None, |mut file| Ok(file.write_all(text.as_bytes())?))
    }

    fn file_names(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        names
    }

    #[test]
    fn creates_and_replaces() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a");
        write_text(&path, "longer text").unwrap();
        write_text(&path, "short").unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), "short");
        assert_eq!(file_names(dir.path()), ["a"]);
    }

    #[test]
    fn an_open_file_is_replaced() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a");
        write_text(&path, "old").unwrap();
        let reader = File::open(&path).unwrap();
        write_text(&path, "new").unwrap();
        assert_eq!(io::read_to_string(reader).unwrap(), "old");
        assert_eq!(fs::read_to_string(&path).unwrap(), "new");
        assert_eq!(file_names(dir.path()), ["a"]);
    }

    #[test]
    fn an_error_keeps_the_old_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a");
        write_text(&path, "old").unwrap();
        let result = replace_file(&path, None, |mut file| {
            file.write_all(b"half")?;
            Err(Error::Io("disk full".into()))
        });
        assert_eq!(result, Err(Error::Io("disk full".into())));
        assert_eq!(fs::read_to_string(&path).unwrap(), "old");
        assert_eq!(file_names(dir.path()), ["a"]);
    }

    #[test]
    fn the_unfinished_file_carries_the_name() {
        let dir = tempfile::tempdir().unwrap();
        replace_file(&dir.path().join("store.arrow"), None, |_| {
            let names = file_names(dir.path());
            assert!(matches!(&names[..], [name] if name.starts_with(".store.arrow.")));
            Ok(())
        })
        .unwrap();
        assert_eq!(file_names(dir.path()), ["store.arrow"]);
    }

    #[test]
    fn the_longest_name_is_accepted() {
        let dir = tempfile::tempdir().unwrap();
        for name in ["a".repeat(255), "\u{1F600}".repeat(63)] {
            write_text(&dir.path().join(&name), "text").unwrap();
        }
        assert_eq!(file_names(dir.path()).len(), 2);
    }

    #[test]
    fn a_missing_directory_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let result = write_text(&dir.path().join("missing/a"), "text");
        assert!(matches!(result, Err(Error::Io(_))));
    }

    #[test]
    fn the_text_for_a_file_in_use_names_the_causes_and_solutions() {
        let violation = io::Error::from_raw_os_error(SHARING_VIOLATION);
        assert_eq!(
            in_use(&violation, None),
            format!(
                "the file is probably in use. Close the software that uses it, or save under \
                 another name. The old file is unchanged. Windows reports: {violation}"
            )
        );
        let denied = io::Error::from_raw_os_error(ACCESS_DENIED);
        assert_eq!(
            in_use(&denied, Some("Read it again.")),
            format!(
                "the file is probably in use, or you do not have the rights to replace it. \
                 Close the software that uses it, or save under another name. Read it again. \
                 The old file is unchanged. Windows reports: {denied}"
            )
        );
    }

    #[cfg(windows)]
    mod windows {
        use std::os::windows::fs::OpenOptionsExt;

        use super::*;

        const SHARE_READ: u32 = 1;
        const SHARE_WRITE: u32 = 2;

        fn error_of_writing(path: &Path) -> String {
            let Err(Error::Io(message)) = write_text(path, "new") else {
                panic!("the file was replaced");
            };
            assert!(message.contains("(os error "), "{message}");
            assert_eq!(fs::read_to_string(path).unwrap(), "old");
            assert_eq!(file_names(path.parent().unwrap()), ["a"]);
            message
        }

        #[test]
        fn the_error_for_a_file_in_use_has_a_solution() {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("a");
            write_text(&path, "old").unwrap();
            // The first reader refuses the opening, and the second one the renaming.
            for share in [SHARE_READ, SHARE_READ | SHARE_WRITE] {
                let mut options = OpenOptions::new();
                let reader = options.read(true).share_mode(share).open(&path).unwrap();
                let message = error_of_writing(&path);
                assert!(message.contains("in use"), "{message}");
                drop(reader);
            }
        }

        #[test]
        fn a_write_protected_file_is_not_said_to_be_in_use() {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("a");
            write_text(&path, "old").unwrap();
            let mut permissions = fs::metadata(&path).unwrap().permissions();
            permissions.set_readonly(true);
            fs::set_permissions(&path, permissions).unwrap();
            let message = error_of_writing(&path);
            assert!(!message.contains("in use"), "{message}");
        }
    }

    #[cfg(unix)]
    mod unix {
        use std::os::unix::fs::{MetadataExt, PermissionsExt, chown, symlink};
        use std::process::Command;

        use super::*;

        fn mode(path: &Path) -> u32 {
            fs::metadata(path).unwrap().permissions().mode() & 0o777
        }

        #[cfg(any(target_os = "linux", target_vendor = "apple"))]
        #[test]
        fn only_a_refused_sync_is_repeated() {
            use rustix::io::Errno;

            let file = tempfile::tempfile().unwrap();
            for refused in [Errno::NOTSUP, Errno::NOTTY, Errno::INVAL] {
                or_plain_sync(Err(refused.into()), &file).unwrap();
            }
            for failed in [Errno::NOSPC, Errno::DQUOT, Errno::IO] {
                let error = or_plain_sync(Err(failed.into()), &file).unwrap_err();
                assert_eq!(Errno::from_io_error(&error), Some(failed));
            }
        }

        #[test]
        fn a_new_file_has_the_default_permissions() {
            let dir = tempfile::tempdir().unwrap();
            let created = dir.path().join("created");
            File::create(&created).unwrap();
            let path = dir.path().join("a");
            write_text(&path, "text").unwrap();
            assert_eq!(mode(&path), mode(&created));
        }

        #[test]
        fn permissions_of_the_old_file_stay() {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("a");
            write_text(&path, "old").unwrap();
            fs::set_permissions(&path, fs::Permissions::from_mode(0o660)).unwrap();
            write_text(&path, "new").unwrap();
            assert_eq!(mode(&path), 0o660);
        }

        #[test]
        fn the_group_of_the_old_file_stays() {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("a");
            write_text(&path, "old").unwrap();
            let own = fs::metadata(&path).unwrap().gid();
            let groups = Command::new("id").arg("-G").output().unwrap().stdout;
            let groups = String::from_utf8(groups).unwrap();
            let mut groups = groups.split_whitespace().map(|gid| gid.parse().unwrap());
            let Some(other) = groups.find(|gid| *gid != own) else {
                return; // This user has one group only.
            };
            chown(&path, None, Some(other)).unwrap();
            fs::set_permissions(&path, fs::Permissions::from_mode(0o660)).unwrap();
            write_text(&path, "new").unwrap();
            assert_eq!(fs::metadata(&path).unwrap().gid(), other);
            assert_eq!(mode(&path), 0o660);
        }

        /// Whether `setfacl` ran; not every system and file system has it.
        fn set_access_list(arguments: &[&str], path: &Path) -> bool {
            let status = Command::new("setfacl").args(arguments).arg(path).status();
            status.is_ok_and(|status| status.success())
        }

        fn access_list(path: &Path) -> String {
            let output = Command::new("getfacl").arg("-cpnE").arg(path).output();
            String::from_utf8(output.unwrap().stdout).unwrap()
        }

        #[test]
        fn an_access_control_list_stays() {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("a");
            write_text(&path, "old").unwrap();
            fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
            if !set_access_list(&["-m", "u:65534:rw"], &path) {
                return;
            }
            let list = access_list(&path);
            write_text(&path, "new").unwrap();
            assert_eq!(access_list(&path), list);
            assert!(list.contains("group::---"), "{list}");
        }

        #[test]
        fn a_list_of_the_directory_grants_nothing_on_an_old_file() {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("a");
            write_text(&path, "old").unwrap();
            fs::set_permissions(&path, fs::Permissions::from_mode(0o660)).unwrap();
            if !set_access_list(&["-d", "-m", "u:65534:rw"], dir.path()) {
                return;
            }
            let list = access_list(&path);
            write_text(&path, "new").unwrap();
            assert_eq!(access_list(&path), list);
            assert!(!list.contains("65534"), "{list}");
        }

        #[test]
        fn nobody_gains_a_right_where_the_group_or_the_list_is_refused() {
            for (old, new) in [
                (0o660, 0o600),
                (0o664, 0o644),
                (0o640, 0o600),
                (0o604, 0o600),
                (0o666, 0o666),
            ] {
                assert_eq!(safe_mode(old, true, Some(false)), old);
                assert_eq!(safe_mode(old, true, Some(true)), old);
                assert_eq!(safe_mode(old, false, Some(false)), new);
                assert_eq!(safe_mode(old, false, Some(true)), 0o600);
                assert_eq!(safe_mode(old, true, None), 0o600);
                assert_eq!(safe_mode(old, false, None), 0o600);
            }
        }

        #[test]
        fn an_unfinished_file_is_private_if_the_old_one_was() {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("a");
            write_text(&path, "old").unwrap();
            fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
            replace_file(&path, None, |file| {
                assert_eq!(file.metadata()?.permissions().mode() & 0o777, 0o600);
                Ok(())
            })
            .unwrap();
        }

        #[cfg(target_os = "linux")]
        #[test]
        fn a_pipe_takes_the_bytes() {
            use std::io::Read;
            use std::os::fd::AsRawFd;

            let (mut reader, writer) = io::pipe().unwrap();
            let path = format!("/dev/fd/{}", writer.as_raw_fd());
            write_text(Path::new(&path), "text").unwrap();
            drop(writer);
            let mut text = String::new();
            reader.read_to_string(&mut text).unwrap();
            assert_eq!(text, "text");
        }

        #[test]
        fn a_write_protected_file_is_refused() {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("a");
            write_text(&path, "old").unwrap();
            fs::set_permissions(&path, fs::Permissions::from_mode(0o444)).unwrap();
            if OpenOptions::new().write(true).open(&path).is_ok() {
                return; // The superuser may write to every file.
            }
            assert!(matches!(write_text(&path, "new"), Err(Error::Io(_))));
            assert_eq!(fs::read_to_string(&path).unwrap(), "old");
        }

        #[test]
        fn symbolic_links_stay() {
            let dir = tempfile::tempdir().unwrap();
            fs::create_dir(dir.path().join("data")).unwrap();
            let target = dir.path().join("data/a");
            let outer = dir.path().join("outer");
            symlink("data/a", dir.path().join("inner")).unwrap();
            symlink("inner", &outer).unwrap();
            for text in ["through a dangling link", "through a link to a file"] {
                write_text(&outer, text).unwrap();
                assert!(fs::symlink_metadata(&outer).unwrap().is_symlink());
                assert_eq!(fs::read_to_string(&target).unwrap(), text);
            }
            assert_eq!(file_names(&dir.path().join("data")), ["a"]);
        }

        #[test]
        fn a_device_is_written_directly() {
            write_text(Path::new("/dev/null"), "text").unwrap();
            assert!(!fs::metadata("/dev/null").unwrap().is_file());
        }
    }
}
