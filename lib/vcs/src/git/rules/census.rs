//! The census of one rules file: what each of its rules matches in the
//! worktree, the other rules files in effect, and suggestions.

use std::{
	ffi::OsString,
	fs,
	path::{Path, PathBuf},
	sync::atomic::AtomicBool,
	time::Duration,
};

use gix::{bstr::BStr, glob::pattern::Case, index::entry::Mode};
use stencil_data::rules::{self, Facts, Flavor, Large, RuleFacts, Source, State, Suggestion};
use stencil_hash::{HashMap, HashSet};
use stencil_thread::{Qos, fan_out};

use super::{
	Clock, Place, case, global_excludes, label,
	matcher::{self, Attributes, Ignores},
	rel_to, same_path,
};
use crate::{
	error::{Error, Result},
	git::{Excludes, GitRepo, open::load_index_unverified},
};

/// Files at least this big belong in Git LFS.
const LARGE: u64 = 5 * 1024 * 1024;
/// Largest matches kept per rule.
const TOP: usize = 8;
/// Suggestions kept.
const SUGGESTIONS: usize = 6;

impl GitRepo {
	/// Measures the rules of `text` (the contents of `file`, saved or not) in
	/// the worktree under `file`'s folder, spending about `budget` (figures
	/// cut short are marked partial) and stopping soon after `cancel` is set.
	///
	/// Ignore files git reads (`.gitignore`, `info/exclude`) are measured
	/// with git's precedence: deeper `.gitignore` files win over `text`, which
	/// wins over the ones above it, `info/exclude` and `core.excludesFile`.
	/// Other ignore files (`.dockerignore`, …) are measured as
	/// [`census_standalone`] does. For attributes files, `Facts::lfs` says
	/// whether the repository's configuration (any level) names the LFS
	/// filter (`filter.lfs.process` or `filter.lfs.clean`).
	///
	/// # Errors
	/// The repository or its index could not be read.
	pub fn census(
		&self,
		file: &Path,
		text: &str,
		flavor: Flavor,
		generation: u64,
		cancel: &AtomicBool,
		budget: Duration,
	) -> Result<Facts> {
		const OP: &str = "git rules census";
		let _span =
			tracing::debug_span!("rules_census", file = %file.display(), generation).entered();
		let place = Place::of(self, file);
		if !place.git {
			return Ok(census_standalone(file, text, flavor, generation, cancel, budget));
		}
		let clock = Clock::start(budget, cancel);
		let repo = self.gix()?;
		let index = load_index_unverified(&repo, OP)?;
		let case = case(&repo);
		let mut facts = match flavor {
			Flavor::Ignore => {
				let tracked = Tracked::new(&index);
				let this = Ignores::parse(text.as_bytes(), place.base_rel.clone());
				let weaker = self.weaker_ignores(&repo, &place, file);
				let weaker_lists: Vec<&Ignores> = weaker.iter().map(|loaded| &loaded.list).collect();
				let mut walk =
					IgnoreWalk::new(&this, &weaker_lists, Some(&tracked), file, case, &clock);
				walk.run(&place.base, &place.base_rel);
				for (idx, paths) in tracked_matches(&this, &index, case, &clock) {
					walk.tally[idx].tracked = paths;
				}
				let nested = std::mem::take(&mut walk.nested);
				let untracked = std::mem::take(&mut walk.untracked);
				let mut facts = walk.finish(text);
				facts.sources = sources(self.root(), file, &this, &weaker, nested);
				facts.untracked = tracked.suggest(untracked);
				facts
			},
			Flavor::Attributes => {
				let this = Attributes::parse(text.as_bytes(), place.base_rel.clone());
				let mut stack = repo
					.attributes_only(
						&index,
						gix::worktree::stack::state::attributes::Source::WorktreeThenIdMapping,
					)
					.map_err(|err| Error::backend(OP, err))?
					.detach();
				let info = self.info().common_dir.join("info");
				// The `filter` other attributes files give a path: whether
				// they win over this file (`info/attributes`, deeper ones)
				// and whether it is `lfs`.
				let mut elsewhere = |rel: &str| -> Option<(bool, bool)> {
					let mut outcome = stack.selected_attribute_matches(["filter"]);
					let platform = stack
						.at_entry(BStr::new(rel), Some(Mode::FILE), &repo.objects)
						.ok()?;
					platform.matching_attributes(&mut outcome);
					let found = outcome.iter_selected().next()?;
					let source = found.location.source?;
					let folder = source.parent()?;
					if same_path(source, file) {
						return None;
					}
					let stronger = same_path(folder, &info)
						|| rel_to(&place.base, folder).is_some_and(|rel| !rel.is_empty());
					let lfs = matches!(
						found.assignment.state,
						gix::attrs::StateRef::Value(value) if value.as_bstr() == "lfs"
					);
					Some((stronger, lfs))
				};
				let mut excludes = self.excludes()?;
				let mut facts = attributes_census(
					&this,
					text,
					&place.base,
					case,
					&clock,
					Some(&mut excludes),
					&mut elsewhere,
				);
				facts.lfs = lfs_configured(&repo);
				facts
			},
		};
		facts.generation = generation;
		Ok(facts)
	}

	/// The ignore files weaker than one at `place` for the paths below it,
	/// strongest first: the `.gitignore` files of the folders above it,
	/// `info/exclude` and the global excludes file (those that exist).
	fn weaker_ignores(&self, repo: &gix::Repository, place: &Place, file: &Path) -> Vec<Loaded> {
		let root = self.root();
		let mut out = Vec::new();
		let mut load = |path: PathBuf, base: String, global: bool| {
			if same_path(&path, file) {
				return;
			}
			if let Ok(text) = fs::read(&path) {
				out.push(Loaded { list: Ignores::parse(&text, base), path, global });
			}
		};
		let folders = place.base_rel.trim_end_matches('/');
		if !folders.is_empty() {
			let mut ends: Vec<usize> = folders.match_indices('/').map(|(slash, _)| slash).collect();
			ends.reverse();
			for end in ends {
				let base = &folders[..end];
				load(root.join(base).join(".gitignore"), format!("{base}/"), false);
			}
			load(root.join(".gitignore"), String::new(), false);
		}
		load(self.info().common_dir.join("info/exclude"), String::new(), false);
		if let Some(global) = global_excludes(repo) {
			load(global, String::new(), true);
		}
		out
	}
}

/// [`GitRepo::census`] for a rules file outside any repository, or one git
/// does not read (`.dockerignore`, `.npmignore`, …): its own patterns,
/// gitignore-style, relative to its folder. `Facts::standalone` is set.
pub fn census_standalone(
	file: &Path,
	text: &str,
	flavor: Flavor,
	generation: u64,
	cancel: &AtomicBool,
	budget: Duration,
) -> Facts {
	let _span =
		tracing::debug_span!("rules_census_standalone", file = %file.display(), generation).entered();
	let clock = Clock::start(budget, cancel);
	let place = Place::standalone(file);
	let mut facts = match flavor {
		Flavor::Ignore => {
			let this = Ignores::parse(text.as_bytes(), String::new());
			let mut walk = IgnoreWalk::new(&this, &[], None, file, Case::Sensitive, &clock);
			walk.run(&place.base, "");
			let mut facts = walk.finish(text);
			facts.sources = vec![Source {
				label:  file
					.file_name()
					.map_or_else(String::new, |name| name.to_string_lossy().into_owned()),
				path:   file.to_string_lossy().into_owned(),
				rules:  this.patterns.len(),
				this:   true,
				global: false,
			}];
			facts
		},
		Flavor::Attributes => {
			let this = Attributes::parse(text.as_bytes(), String::new());
			// Outside a repository no configuration sets up LFS: `lfs` stays
			// false.
			attributes_census(&this, text, &place.base, Case::Sensitive, &clock, None, &mut |_| None)
		},
	};
	facts.generation = generation;
	facts.standalone = true;
	facts
}

/// An ignore file read from disk.
struct Loaded {
	/// Its patterns.
	list:   Ignores,
	/// Where it is.
	path:   PathBuf,
	/// It is the global excludes file.
	global: bool,
}

/// What one rule matched so far.
#[derive(Default)]
struct Tally {
	/// Files.
	files:   u64,
	/// Folders.
	folders: u64,
	/// Bytes of both.
	bytes:   u64,
	/// A count was cut short.
	partial: bool,
	/// Tracked files it matches (repo-relative).
	tracked: Vec<String>,
	/// The largest matches, kept sorted descending by bytes (then ascending by
	/// path) up to [`TOP`].
	top:     Vec<(String, u64, bool)>,
}

impl Tally {
	/// Whether `(bytes, path)` belongs in the sorted [`TOP`] largest matches.
	fn enters_top(&self, path: &str, bytes: u64) -> bool {
		let Some((last_path, last_bytes, _)) = self.top.last() else {
			return true;
		};
		self.top.len() < TOP
			|| bytes > *last_bytes
			|| (bytes == *last_bytes && path < last_path.as_str())
	}

	/// Inserts an owned `(path, bytes, folder)` into the sorted [`TOP`] list.
	fn insert_top(&mut self, path: String, bytes: u64, folder: bool) {
		let pos = self
			.top
			.partition_point(|(p, b, _)| *b > bytes || (*b == bytes && p.as_str() < path.as_str()));
		if pos >= TOP {
			return;
		}
		if self.top.len() == TOP {
			self.top.pop();
		}
		self.top.insert(pos, (path, bytes, folder));
	}

	/// Counts a file or a measured folder (`files` inside it), allocating
	/// `path` only when it makes the [`TOP`] largest matches.
	fn add(&mut self, path: &str, files: u64, bytes: u64, folder: bool) {
		if folder {
			self.folders += 1;
		}
		self.files += files;
		self.bytes += bytes;
		if self.enters_top(path, bytes) {
			self.insert_top(path.to_owned(), bytes, folder);
		}
	}

	/// Like [`Self::add`] when the caller already owns `path`.
	fn add_owned(&mut self, path: String, files: u64, bytes: u64, folder: bool) {
		if folder {
			self.folders += 1;
		}
		self.files += files;
		self.bytes += bytes;
		if self.enters_top(&path, bytes) {
			self.insert_top(path, bytes, folder);
		}
	}

	/// The figures for the view.
	fn into_facts(self, partial: bool) -> RuleFacts {
		RuleFacts {
			files:   self.files,
			folders: self.folders,
			bytes:   self.bytes,
			partial: self.partial || partial,
			tracked: self.tracked,
			top:     self.top,
		}
	}
}

/// `tallies` (by line) in the order of the rules model's rules of `text`.
fn per_rule(
	text: &str,
	flavor: Flavor,
	mut tallies: HashMap<usize, Tally>,
	partial: bool,
) -> Vec<RuleFacts> {
	rules::parse(text, flavor)
		.rules
		.iter()
		.map(|rule| {
			tallies
				.remove(&rule.line)
				.unwrap_or_default()
				.into_facts(partial)
		})
		.collect()
}

/// Paths in the index: to tell tracked files from untracked ones and to keep
/// suggestions from ignoring tracked names. Borrows directly from the index
/// so building the table allocates no per-entry path strings.
struct Tracked<'idx> {
	/// Every entry's path (repo-relative).
	files:     HashSet<&'idx str>,
	/// Every folder holding an entry, without the trailing `/`.
	dirs:      HashSet<&'idx str>,
	/// Every entry's key from [`with_file_key`].
	keys:      HashSet<String>,
	/// Every folder name holding an entry.
	dir_names: HashSet<&'idx str>,
}

impl<'idx> Tracked<'idx> {
	/// The paths of `index`.
	fn new(index: &'idx gix::index::File) -> Self {
		let count = index.entries().len();
		let mut tracked = Self {
			files:     HashSet::with_capacity_and_hasher(count, Default::default()),
			dirs:      HashSet::default(),
			keys:      HashSet::default(),
			dir_names: HashSet::default(),
		};
		for entry in index.entries() {
			let Ok(path) = std::str::from_utf8(entry.path(index)) else {
				continue;
			};
			if !tracked.files.insert(path) {
				continue;
			}
			let name = path.rsplit('/').next().unwrap_or(path);
			with_file_key(name, |key| {
				if !tracked.keys.contains(key) {
					tracked.keys.insert(key.to_owned());
				}
			});
			for (slash, _) in path.rmatch_indices('/') {
				let dir = &path[..slash];
				if !tracked.dirs.insert(dir) {
					break;
				}
				let dir_name = dir.rsplit('/').next().unwrap_or(dir);
				tracked.dir_names.insert(dir_name);
			}
		}
		tracked
	}

	/// The `counts` of untracked, not ignored paths by pattern, biggest
	/// first, without patterns that would ignore tracked paths too.
	fn suggest(&self, counts: HashMap<String, u64>) -> Vec<Suggestion> {
		let mut out: Vec<Suggestion> = counts
			.into_iter()
			.filter(|(pattern, _)| match pattern.strip_suffix('/') {
				Some(dir) => !self.dir_names.contains(dir),
				None => !self.keys.contains(pattern),
			})
			.map(|(pattern, count)| Suggestion { pattern, count })
			.collect();
		out.sort_by(|a, b| {
			b.count
				.cmp(&a.count)
				.then_with(|| a.pattern.cmp(&b.pattern))
		});
		out.truncate(SUGGESTIONS);
		out
	}
}

/// Calls `f` with the pattern grouping `name`: `*.ext`, or `name` itself for
/// dotfiles and names without an extension, without heap allocation for
/// extensions up to 127 bytes.
fn with_file_key<R>(name: &str, f: impl FnOnce(&str) -> R) -> R {
	match name.rfind('.') {
		Some(dot) if dot > 0 && dot + 1 < name.len() => {
			let ext = &name[dot..];
			if ext.len() < 128 {
				let mut buf = [0u8; 128];
				buf[0] = b'*';
				buf[1..=ext.len()].copy_from_slice(ext.as_bytes());
				if let Ok(key) = std::str::from_utf8(&buf[..=ext.len()]) {
					return f(key);
				}
			}
			f(&format!("*{ext}"))
		},
		_ => f(name),
	}
}

/// Calls `f` with `"{dir}/"` without heap allocation for names up to 127 bytes.
fn with_dir_key<R>(dir: &str, f: impl FnOnce(&str) -> R) -> R {
	if dir.len() < 128 {
		let mut buf = [0u8; 128];
		buf[..dir.len()].copy_from_slice(dir.as_bytes());
		buf[dir.len()] = b'/';
		if let Ok(key) = std::str::from_utf8(&buf[..=dir.len()]) {
			return f(key);
		}
	}
	f(&format!("{dir}/"))
}

/// Increments `map[key]`, allocating an owned key only on first insertion.
fn bump_count(map: &mut HashMap<String, u64>, key: &str) {
	if let Some(count) = map.get_mut(key) {
		*count += 1;
	} else {
		map.insert(key.to_owned(), 1);
	}
}

/// Which ignore file decides a path, from the walk's point of view.
enum Decision {
	/// A pattern of the file measured.
	This(usize),
	/// Another file: whether it ignores the path.
	Other(bool),
	/// No pattern matches.
	None,
}

/// A folder ignored by a rule, measured after the walk.
struct Pending {
	/// The rule.
	rule:    usize,
	/// The folder, relative to the measured file's folder.
	local:   String,
	/// The folder (absolute).
	abs:     PathBuf,
	/// The folder (repo-relative, with a trailing `/`) when it holds tracked
	/// files, which are not ignored.
	tracked: Option<String>,
	/// Files below it.
	files:   u64,
	/// Their bytes.
	bytes:   u64,
	/// The measurement ran out of time.
	cut:     bool,
}

impl Pending {
	/// Counts the files below the folder and their bytes, leaving out tracked
	/// ones, until `clock` is up.
	fn measure(&mut self, tracked: Option<&Tracked<'_>>, clock: &Clock<'_>) {
		let mut abs_buf = self.abs.clone();
		let mut rel_buf = self.tracked.clone();
		let mut dirs = Vec::new();
		self.measure_dir(&mut abs_buf, &mut rel_buf, &mut dirs, tracked, clock);
	}

	fn measure_dir(
		&mut self,
		abs_buf: &mut PathBuf,
		rel_buf: &mut Option<String>,
		dirs: &mut Vec<OsString>,
		tracked: Option<&Tracked<'_>>,
		clock: &Clock<'_>,
	) {
		if clock.up() {
			self.cut = true;
			return;
		}
		let mark = dirs.len();
		let rel_len = rel_buf.as_ref().map(String::len);
		// Close this directory's handle before recursing into subdirectories so
		// deep trees hold at most one directory descriptor at a time.
		{
			let Ok(entries) = fs::read_dir(&*abs_buf) else {
				return;
			};
			for entry in entries.flatten() {
				if clock.cancelled() {
					self.cut = true;
					break;
				}
				let Ok(file_type) = entry.file_type() else {
					continue;
				};
				let is_dir = file_type.is_dir();
				if !is_dir && rel_buf.is_none() {
					self.files += 1;
					self.bytes += entry.metadata().map_or(0, |meta| meta.len());
					continue;
				}
				let file_name = entry.file_name();
				if is_dir {
					dirs.push(file_name);
					continue;
				}
				let is_tracked = if let Some(rel) = rel_buf.as_mut() {
					rel.push_str(&file_name.to_string_lossy());
					let found = tracked.is_some_and(|tracked| tracked.files.contains(rel.as_str()));
					if let Some(len) = rel_len {
						rel.truncate(len);
					}
					found
				} else {
					false
				};
				if is_tracked {
					continue;
				}
				self.files += 1;
				self.bytes += entry.metadata().map_or(0, |meta| meta.len());
			}
		}
		if self.cut {
			dirs.truncate(mark);
			return;
		}
		while dirs.len() > mark {
			let name = dirs.pop().expect("queued child directory");
			abs_buf.push(&name);
			if let Some(rel) = rel_buf.as_mut() {
				rel.push_str(&name.to_string_lossy());
				rel.push('/');
			}
			self.measure_dir(abs_buf, rel_buf, dirs, tracked, clock);
			abs_buf.pop();
			if let (Some(rel), Some(len)) = (rel_buf.as_mut(), rel_len) {
				rel.truncate(len);
			}
			if self.cut {
				dirs.truncate(mark);
				return;
			}
		}
	}
}

/// The walk of an ignore file's folder.
struct IgnoreWalk<'a> {
	/// Path matching.
	case:      Case,
	/// The patterns measured.
	this:      &'a Ignores,
	/// The ignore files weaker than `this`, strongest first.
	weaker:    &'a [&'a Ignores],
	/// The index's paths; `None` outside git (no nested `.gitignore` files,
	/// nothing tracked or untracked).
	tracked:   Option<&'a Tracked<'a>>,
	/// The file measured.
	this_file: &'a Path,
	/// When to stop.
	clock:     &'a Clock<'a>,
	/// Per pattern of `this`.
	tally:     Vec<Tally>,
	/// Ignored folders to measure.
	pending:   Vec<Pending>,
	/// The `.gitignore` files below the measured one, with their rule counts.
	nested:    Vec<(PathBuf, usize)>,
	/// Untracked, not ignored files by [`with_file_key`] or top untracked
	/// folder ([`with_dir_key`]).
	untracked: HashMap<String, u64>,
	/// The walk ran out of time.
	cut:       bool,
}

impl<'a> IgnoreWalk<'a> {
	/// A walk measuring `this`.
	fn new(
		this: &'a Ignores,
		weaker: &'a [&'a Ignores],
		tracked: Option<&'a Tracked<'a>>,
		this_file: &'a Path,
		case: Case,
		clock: &'a Clock<'a>,
	) -> Self {
		Self {
			case,
			this,
			weaker,
			tracked,
			this_file,
			clock,
			tally: this.patterns.iter().map(|_| Tally::default()).collect(),
			pending: Vec::new(),
			nested: Vec::new(),
			untracked: HashMap::default(),
			cut: false,
		}
	}

	/// Walks the folder `abs` (`rel` from the walk's root).
	fn run(&mut self, abs: &Path, rel: &str) {
		let mut deeper = Vec::new();
		let mut dirs = Vec::new();
		let mut abs_buf = abs.to_path_buf();
		let mut rel_buf = String::with_capacity(rel.len() + 128);
		rel_buf.push_str(rel);
		self.visit(&mut abs_buf, &mut rel_buf, &mut deeper, &mut dirs, None);
	}

	/// Who decides `rel`: the deepest file with a matching pattern.
	fn decide(&self, deeper: &[Ignores], rel: &str, is_dir: bool) -> Decision {
		for list in deeper.iter().rev() {
			if let Some(idx) = list.last(rel, is_dir, self.case) {
				return Decision::Other(!list.negated(idx));
			}
		}
		if let Some(idx) = self.this.last(rel, is_dir, self.case) {
			return Decision::This(idx);
		}
		for list in self.weaker {
			if let Some(idx) = list.last(rel, is_dir, self.case) {
				return Decision::Other(!list.negated(idx));
			}
		}
		Decision::None
	}

	/// Walks one folder that is not ignored, reusing `abs_buf` and `rel_buf`
	/// across entries to avoid per-entry path allocations.
	fn visit(
		&mut self,
		abs_buf: &mut PathBuf,
		rel_buf: &mut String,
		deeper: &mut Vec<Ignores>,
		dirs: &mut Vec<(String, bool)>,
		untracked_top: Option<&str>,
	) {
		if self.clock.up() {
			self.cut = true;
			return;
		}
		let mut pushed = false;
		if self.tracked.is_some() {
			abs_buf.push(".gitignore");
			if abs_buf.as_path() != self.this_file
				&& let Ok(text) = fs::read(&*abs_buf)
			{
				let list = Ignores::parse(&text, rel_buf.clone());
				self.nested.push((abs_buf.clone(), list.patterns.len()));
				deeper.push(list);
				pushed = true;
			}
			abs_buf.pop();
		}
		let dir_rel_len = rel_buf.len();
		let mark = dirs.len();
		if let Ok(entries) = fs::read_dir(&*abs_buf) {
			for entry in entries.flatten() {
				if self.clock.cancelled() {
					self.cut = true;
					break;
				}
				let Ok(name) = entry.file_name().into_string() else {
					continue;
				};
				let Ok(file_type) = entry.file_type() else {
					continue;
				};
				if name == ".git" {
					continue;
				}
				let is_dir = file_type.is_dir();
				rel_buf.truncate(dir_rel_len);
				rel_buf.push_str(&name);
				let tracked = self.tracked;
				let is_tracked = |rel: &str| tracked.is_some_and(|tracked| tracked.files.contains(rel));
				let decision = self.decide(deeper, rel_buf, is_dir);
				// A path a `!` rule keeps on purpose is no suggestion.
				let kept = matches!(decision, Decision::This(_) | Decision::Other(false));
				match decision {
					Decision::This(idx) if !self.this.negated(idx) => {
						let local = &rel_buf[self.this.base.len()..];
						if is_dir {
							let holds_tracked =
								tracked.is_some_and(|tracked| tracked.dirs.contains(rel_buf.as_str()));
							abs_buf.push(&name);
							let abs_path = abs_buf.clone();
							abs_buf.pop();
							let tracked_rel = holds_tracked.then(|| {
								let mut s = String::with_capacity(rel_buf.len() + 1);
								s.push_str(rel_buf);
								s.push('/');
								s
							});
							self.pending.push(Pending {
								rule:    idx,
								local:   local.to_owned(),
								abs:     abs_path,
								tracked: tracked_rel,
								files:   0,
								bytes:   0,
								cut:     false,
							});
						} else if !is_tracked(rel_buf) {
							let size = entry.metadata().map_or(0, |meta| meta.len());
							self.tally[idx].add(local, 1, size, false);
						}
						continue;
					},
					Decision::Other(true) => continue,
					Decision::This(idx) => {
						// A re-include: what it keeps.
						if is_dir {
							self.tally[idx].folders += 1;
						} else {
							let local = &rel_buf[self.this.base.len()..];
							let size = entry.metadata().map_or(0, |meta| meta.len());
							self.tally[idx].add(local, 1, size, false);
						}
					},
					Decision::Other(false) | Decision::None => {},
				}
				if is_dir {
					if let Some(tracked) = tracked {
						// A submodule or a nested repository: not ours.
						if tracked.files.contains(rel_buf.as_str()) {
							continue;
						}
						abs_buf.push(&name);
						abs_buf.push(".git");
						let is_nested_repo = abs_buf.exists();
						abs_buf.pop();
						abs_buf.pop();
						if is_nested_repo {
							continue;
						}
					}
					let top_is_self = untracked_top.is_none()
						&& tracked.is_some_and(|tracked| !tracked.dirs.contains(rel_buf.as_str()));
					dirs.push((name, top_is_self));
				} else if tracked.is_some() && !kept && !is_tracked(rel_buf) {
					match untracked_top {
						Some(dir) => with_dir_key(dir, |key| bump_count(&mut self.untracked, key)),
						None => with_file_key(&name, |key| bump_count(&mut self.untracked, key)),
					}
				}
			}
		}
		if !self.cut {
			while dirs.len() > mark {
				let (name, top_is_self) = dirs.pop().expect("queued child directory");
				abs_buf.push(&name);
				rel_buf.truncate(dir_rel_len);
				rel_buf.push_str(&name);
				rel_buf.push('/');
				let top = untracked_top.or_else(|| top_is_self.then_some(name.as_str()));
				self.visit(abs_buf, rel_buf, deeper, dirs, top);
				abs_buf.pop();
				if self.cut {
					break;
				}
			}
		}
		dirs.truncate(mark);
		rel_buf.truncate(dir_rel_len);
		if pushed {
			deeper.pop();
		}
	}

	/// Measures the ignored folders (in parallel) and gives the figures.
	fn finish(mut self, text: &str) -> Facts {
		let tracked = self.tracked;
		let clock = self.clock;
		fan_out(Qos::Utility, self.pending.iter_mut(), |pending| pending.measure(tracked, clock));
		for pending in self.pending {
			let tally = &mut self.tally[pending.rule];
			tally.partial |= pending.cut;
			tally.add_owned(pending.local, pending.files, pending.bytes, true);
		}
		let tallies = self
			.this
			.patterns
			.iter()
			.map(|(_, line)| *line)
			.zip(self.tally)
			.collect();
		Facts { rules: per_rule(text, Flavor::Ignore, tallies, self.cut), ..Facts::default() }
	}
}

/// The tracked files each pattern of `this` ignores, by matching the index
/// against `this` alone (ignoring a tracked file does nothing until it is
/// untracked).
fn tracked_matches(
	this: &Ignores,
	index: &gix::index::File,
	case: Case,
	clock: &Clock<'_>,
) -> HashMap<usize, Vec<String>> {
	let mut out: HashMap<usize, Vec<String>> = HashMap::default();
	let mut memo: HashMap<&str, Option<usize>> = HashMap::default();
	let mut last: Option<&BStr> = None;
	for entry in index.entries() {
		if clock.cancelled() {
			break;
		}
		let path = entry.path(index);
		if last == Some(path) {
			continue;
		}
		last = Some(path);
		let Ok(path) = std::str::from_utf8(path) else {
			continue;
		};
		if !path.starts_with(this.base.as_str()) {
			continue;
		}
		let is_dir = entry.mode == Mode::COMMIT;
		let decider = path
			.rfind('/')
			.and_then(|slash| ignored_folder(this, &path[..slash], case, &mut memo))
			.or_else(|| {
				this
					.last(path, is_dir, case)
					.filter(|&idx| !this.negated(idx))
			});
		if let Some(idx) = decider {
			out.entry(idx).or_default().push(path.to_owned());
		}
	}
	out
}

/// The pattern of `this` ignoring the folder `dir` (repo-relative, no
/// trailing `/`) or one above it, below `this`'s folder.
fn ignored_folder<'idx>(
	this: &Ignores,
	dir: &'idx str,
	case: Case,
	memo: &mut HashMap<&'idx str, Option<usize>>,
) -> Option<usize> {
	if dir.len() < this.base.len() {
		return None;
	}
	if let Some(&found) = memo.get(dir) {
		return found;
	}
	let found = dir
		.rfind('/')
		.and_then(|slash| ignored_folder(this, &dir[..slash], case, memo))
		.or_else(|| this.last(dir, true, case).filter(|&idx| !this.negated(idx)));
	memo.insert(dir, found);
	found
}

/// The ignore files in effect below `file`'s folder, strongest first: the
/// `.gitignore` files below it (deepest first), `file` itself, then the
/// `weaker` ones.
fn sources(
	root: &Path,
	file: &Path,
	this: &Ignores,
	weaker: &[Loaded],
	nested: Vec<(PathBuf, usize)>,
) -> Vec<Source> {
	let source = |path: &Path, rules: usize, this: bool, global: bool| Source {
		label: label(root, path),
		path: path.to_string_lossy().into_owned(),
		rules,
		this,
		global,
	};
	let mut deeper: Vec<Source> = nested
		.iter()
		.map(|(path, rules)| source(path, *rules, false, false))
		.collect();
	deeper.sort_by(|a, b| {
		let depth = |source: &Source| source.label.matches('/').count();
		depth(b).cmp(&depth(a)).then_with(|| a.label.cmp(&b.label))
	});
	deeper.push(source(file, this.patterns.len(), true, false));
	deeper.extend(
		weaker
			.iter()
			.map(|loaded| source(&loaded.path, loaded.list.patterns.len(), false, loaded.global)),
	);
	deeper
}

/// Whether Git LFS is set up for `repo`: its configuration (any level, as
/// `git lfs install` writes it) names the LFS filter
/// (`filter.lfs.process` or `filter.lfs.clean`).
fn lfs_configured(repo: &gix::Repository) -> bool {
	let config = repo.config_snapshot();
	["filter.lfs.process", "filter.lfs.clean"]
		.into_iter()
		.any(|key| config.string(key).is_some_and(|value| !value.is_empty()))
}

/// The census of an attributes file: per rule, the files it gives
/// attributes; large files outside Git LFS. `excludes` skips ignored paths
/// (in a repository); `elsewhere` answers what other attributes files say
/// about a path's `filter` ([`GitRepo::census`]).
fn attributes_census(
	this: &Attributes,
	text: &str,
	base: &Path,
	case: Case,
	clock: &Clock<'_>,
	excludes: Option<&mut Excludes>,
	elsewhere: &mut dyn FnMut(&str) -> Option<(bool, bool)>,
) -> Facts {
	let macros: Vec<_> = this.macros.iter().collect();
	let mut walk = AttrsWalk {
		this,
		macros: &macros,
		case,
		clock,
		excludes,
		elsewhere,
		tally: this.rules.iter().map(|_| Tally::default()).collect(),
		large: HashMap::default(),
		cut: false,
	};
	let mut abs_buf = base.to_path_buf();
	let mut rel_buf = String::with_capacity(this.base.len() + 128);
	rel_buf.push_str(&this.base);
	let mut dirs = Vec::new();
	walk.visit(&mut abs_buf, &mut rel_buf, &mut dirs);
	let mut large: Vec<Large> = walk
		.large
		.into_iter()
		.map(|(pattern, (files, bytes))| Large { pattern, files, bytes })
		.collect();
	large.sort_by(|a, b| {
		b.bytes
			.cmp(&a.bytes)
			.then_with(|| a.pattern.cmp(&b.pattern))
	});
	large.truncate(TOP);
	let tallies = this
		.rules
		.iter()
		.map(|rule| rule.line)
		.zip(walk.tally)
		.collect();
	Facts { rules: per_rule(text, Flavor::Attributes, tallies, walk.cut), large, ..Facts::default() }
}

/// Reusable-buffer DFS state for [`attributes_census`].
struct AttrsWalk<'a> {
	this:      &'a Attributes,
	macros:    &'a [&'a (String, Vec<(String, State)>)],
	case:      Case,
	clock:     &'a Clock<'a>,
	excludes:  Option<&'a mut Excludes>,
	elsewhere: &'a mut dyn FnMut(&str) -> Option<(bool, bool)>,
	tally:     Vec<Tally>,
	large:     HashMap<String, (u64, u64)>,
	cut:       bool,
}

impl AttrsWalk<'_> {
	fn visit(&mut self, abs_buf: &mut PathBuf, rel_buf: &mut String, dirs: &mut Vec<String>) {
		if self.clock.up() {
			self.cut = true;
			return;
		}
		let dir_rel_len = rel_buf.len();
		let mark = dirs.len();
		// Close this directory's handle before recursing into subdirectories so
		// deep trees hold at most one directory descriptor at a time.
		{
			let Ok(entries) = fs::read_dir(&*abs_buf) else {
				return;
			};
			for entry in entries.flatten() {
				if self.clock.cancelled() {
					self.cut = true;
					break;
				}
				let Ok(name) = entry.file_name().into_string() else {
					continue;
				};
				let Ok(file_type) = entry.file_type() else {
					continue;
				};
				if name == ".git" {
					continue;
				}
				let is_dir = file_type.is_dir();
				rel_buf.truncate(dir_rel_len);
				rel_buf.push_str(&name);
				if let Some(excludes) = self.excludes.as_deref_mut()
					&& excludes.is_ignored(rel_buf.as_bytes(), is_dir)
				{
					continue;
				}
				if is_dir {
					if self.excludes.is_some() {
						abs_buf.push(&name);
						abs_buf.push(".git");
						let is_nested_repo = abs_buf.exists();
						abs_buf.pop();
						abs_buf.pop();
						if is_nested_repo {
							continue;
						}
					}
					dirs.push(name);
					continue;
				}
				let size = entry.metadata().map_or(0, |meta| meta.len());
				let local = &rel_buf[self.this.base.len()..];
				let mut lfs_here = None;
				for (idx, rule) in self.this.rules.iter().enumerate() {
					if self.this.matches(idx, rel_buf, self.case) {
						self.tally[idx].add(local, 1, size, false);
						if let Some(state) = matcher::assigns(&rule.attrs, "filter", self.macros, 0) {
							lfs_here = Some(matches!(state, State::Value(value) if value == "lfs"));
						}
					}
				}
				if size >= LARGE {
					let covered = match (self.elsewhere)(rel_buf) {
						Some((true, lfs)) => lfs,
						other => lfs_here
							.or_else(|| other.map(|(_, lfs)| lfs))
							.unwrap_or(false),
					};
					if !covered {
						with_file_key(&name, |key| {
							if let Some(group) = self.large.get_mut(key) {
								group.0 += 1;
								group.1 += size;
							} else {
								self.large.insert(key.to_owned(), (1, size));
							}
						});
					}
				}
			}
		}
		if !self.cut {
			while dirs.len() > mark {
				let name = dirs.pop().expect("queued child directory");
				abs_buf.push(&name);
				rel_buf.truncate(dir_rel_len);
				rel_buf.push_str(&name);
				rel_buf.push('/');
				self.visit(abs_buf, rel_buf, dirs);
				abs_buf.pop();
				if self.cut {
					break;
				}
			}
		}
		dirs.truncate(mark);
		rel_buf.truncate(dir_rel_len);
	}
}
