//! Finding voices and the index that belongs to each, as the workbench's 模型库 does.

use std::{
    fs,
    path::{Path, PathBuf},
};

/// How far below the folder voices are looked for.
const DEPTH: usize = 3;

/// Every `.pth` under `folder`, sorted by path.
pub fn list(folder: &Path) -> Vec<PathBuf> {
    fn walk(folder: &Path, depth: usize, found: &mut Vec<PathBuf>) {
        let Ok(entries) = fs::read_dir(folder) else { return };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                if depth < DEPTH {
                    walk(&path, depth + 1, found);
                }
            } else if has_extension(&path, "pth") {
                found.push(path);
            }
        }
    }
    let mut found = Vec::new();
    walk(folder, 0, &mut found);
    found.sort();
    found
}

fn has_extension(path: &Path, extension: &str) -> bool {
    path.extension().is_some_and(|e| e.eq_ignore_ascii_case(extension))
}

fn lower_stem(path: &Path) -> String {
    path.file_stem().map(|s| s.to_string_lossy().to_lowercase()).unwrap_or_default()
}

/// The index trained with `voice`: one in its folder whose name contains the voice's, or the only
/// index next to the only voice. `trained_*.index` files cannot be searched and are passed over.
pub fn index_beside(voice: &Path) -> Option<PathBuf> {
    let folder = voice.parent()?;
    let files: Vec<PathBuf> = fs::read_dir(folder).ok()?.flatten().map(|e| e.path()).collect();
    let mut indexes: Vec<&PathBuf> = files.iter().filter(|p| has_extension(p, "index") && !lower_stem(p).contains("trained")).collect();
    indexes.sort();
    let stem = lower_stem(voice);
    if let Some(named) = indexes.iter().find(|p| lower_stem(p).contains(&stem)) {
        return Some((*named).clone());
    }
    let voices = files.iter().filter(|p| has_extension(p, "pth")).count();
    (indexes.len() == 1 && voices == 1).then(|| indexes[0].clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn folder(name: &str, files: &[&str]) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("rvc-live-voices-{}-{name}", std::process::id()));
        fs::create_dir_all(dir.join("sub")).unwrap();
        for file in files {
            fs::write(dir.join(file), b"").unwrap();
        }
        dir
    }

    #[test]
    fn finds_voices_and_their_index() {
        let dir = folder("named", &["a.pth", "b.pth", "added_IVF1_Flat_a_v2.index", "trained_IVF1_b.index", "sub/c.PTH"]);
        let voices = list(&dir);
        assert_eq!(voices, vec![dir.join("a.pth"), dir.join("b.pth"), dir.join("sub").join("c.PTH")]);
        assert_eq!(index_beside(&dir.join("a.pth")), Some(dir.join("added_IVF1_Flat_a_v2.index")));
        assert_eq!(index_beside(&dir.join("b.pth")), None);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_lone_voice_takes_the_lone_index_whatever_its_name() {
        let dir = folder("lone", &["voice.pth", "something.index"]);
        assert_eq!(index_beside(&dir.join("voice.pth")), Some(dir.join("something.index")));
        fs::remove_dir_all(dir).unwrap();
    }
}
