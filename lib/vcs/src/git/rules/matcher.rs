//! One rules file's patterns matched on their own, gitignore-style below the
//! file's folder: the census measures the text being edited, which gitoxide's
//! stack (reading files from disk) never sees.

use gix::{
	bstr::BStr,
	glob::{
		Pattern,
		pattern::{Case, Mode},
		wildmatch,
	},
};
use stencil_data::rules::State;

/// An ignore file's patterns.
pub(super) struct Ignores {
	/// Each pattern with its 1-based line.
	pub patterns: Vec<(Pattern, usize)>,
	/// The folder they apply below, relative to the walk's root: empty or
	/// ending in `/`.
	pub base:     String,
}

impl Ignores {
	/// Parses ignore `text` that applies below `base`.
	pub fn parse(text: &[u8], base: String) -> Self {
		let patterns = gix::ignore::parse(text, false)
			.map(|(pattern, line, _)| (pattern, line))
			.collect();
		Self { patterns, base }
	}

	/// Whether pattern `idx` re-includes (`!`).
	pub fn negated(&self, idx: usize) -> bool {
		self.patterns[idx].0.is_negative()
	}

	/// The last pattern matching `rel` (relative to the walk's root) itself,
	/// its ancestors aside.
	pub fn last(&self, rel: &str, is_dir: bool, case: Case) -> Option<usize> {
		let local = rel.strip_prefix(self.base.as_str())?;
		if local.is_empty() {
			return None;
		}
		let basename = local.rfind('/').map(|slash| slash + 1);
		self
			.patterns
			.iter()
			.rposition(|(pattern, _)| matches(pattern, local, basename, is_dir, case))
	}

	/// The pattern deciding `rel`, as git does: the first ancestor folder
	/// (below [`Ignores::base`]) a pattern ignores, else the last pattern
	/// matching `rel` itself.
	pub fn decide(&self, rel: &str, is_dir: bool, case: Case) -> Option<usize> {
		let local = rel.strip_prefix(self.base.as_str())?;
		for (slash, _) in local.match_indices('/') {
			let dir = &rel[..self.base.len() + slash];
			if let Some(idx) = self.last(dir, true, case)
				&& !self.negated(idx)
			{
				return Some(idx);
			}
		}
		self.last(rel, is_dir, case)
	}
}

/// Whether `pattern` matches `local` (relative to its file's folder).
fn matches(
	pattern: &Pattern,
	local: &str,
	basename: Option<usize>,
	is_dir: bool,
	case: Case,
) -> bool {
	pattern.matches_repo_relative_path(
		BStr::new(local),
		basename,
		Some(is_dir),
		case,
		wildmatch::Mode::NO_MATCH_SLASH_LITERAL,
	)
}

/// One attributes line: a pattern and what it assigns.
pub(super) struct AttrRule {
	/// The pattern.
	pub pattern: Pattern,
	/// Its 1-based line.
	pub line:    usize,
	/// Its assignments, in order.
	pub attrs:   Vec<(String, State)>,
}

/// An attributes file's rules and macro definitions.
pub(super) struct Attributes {
	/// Pattern lines, in file order.
	pub rules:  Vec<AttrRule>,
	/// `[attr]name …` definitions, in file order.
	pub macros: Vec<(String, Vec<(String, State)>)>,
	/// The folder its patterns apply below: empty or ending in `/`.
	pub base:   String,
}

impl Attributes {
	/// Parses attributes `text` that applies below `base`; invalid lines are
	/// skipped, as git does.
	pub fn parse(text: &[u8], base: String) -> Self {
		let mut rules = Vec::new();
		let mut macros = Vec::new();
		for (kind, assignments, line) in gix::attrs::parse(text).filter_map(Result::ok) {
			let attrs = assignments
				.filter_map(Result::ok)
				.map(|assignment| (assignment.name.as_str().to_owned(), state(assignment.state)))
				.collect();
			match kind {
				gix::attrs::parse::Kind::Pattern(pattern) => {
					rules.push(AttrRule { pattern, line, attrs });
				},
				gix::attrs::parse::Kind::Macro(name) => macros.push((name.as_str().to_owned(), attrs)),
			}
		}
		Self { rules, macros, base }
	}

	/// Whether rule `idx` applies to the file `rel` (relative to the walk's
	/// root).
	pub fn matches(&self, idx: usize, rel: &str, case: Case) -> bool {
		let Some(local) = rel.strip_prefix(self.base.as_str()) else {
			return false;
		};
		let basename = local.rfind('/').map(|slash| slash + 1);
		let pattern = &self.rules[idx].pattern;
		// A folder-only pattern never gives a file attributes.
		!pattern.mode.contains(Mode::MUST_BE_DIR) && matches(pattern, local, basename, false, case)
	}
}

/// Whether the assignments `attrs` touch `name`, directly or through a set
/// macro (one level per definition, as deep as definitions nest).
pub(super) fn assigns<'a>(
	attrs: &'a [(String, State)],
	name: &str,
	macros: &'a [&'a (String, Vec<(String, State)>)],
	depth: usize,
) -> Option<&'a State> {
	const UNSET: &State = &State::Unset;
	let mut found = None;
	for (attr, state) in attrs {
		if attr == name {
			found = Some(state);
		} else if depth < 8 && *state == State::Set {
			if let Some((_, expanded)) = macros
				.iter()
				.rev()
				.find(|(macro_name, _)| macro_name == attr)
			{
				if let Some(state) = assigns(expanded, name, macros, depth + 1) {
					found = Some(state);
				}
			} else if attr == "binary" && matches!(name, "diff" | "merge" | "text") {
				found = Some(UNSET);
			}
		}
	}
	found
}

/// A gitoxide attribute state as the rules model spells it.
pub(super) fn state(state: gix::attrs::StateRef<'_>) -> State {
	match state {
		gix::attrs::StateRef::Set => State::Set,
		gix::attrs::StateRef::Unset => State::Unset,
		gix::attrs::StateRef::Unspecified => State::Unspecified,
		gix::attrs::StateRef::Value(value) => State::Value(value.as_bstr().to_string()),
	}
}
