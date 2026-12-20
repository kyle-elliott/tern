//! jsdiff-compatible diff primitives.
//!
//! The Myers O(ND) core and the line, word and structured-patch helpers
//! preserve jsdiff v9's default tie-breaking and change coalescing, so the
//! runs and hunks match what jsdiff produces for the same tokens. Line
//! helpers work on UTF-8 text and on raw bytes (text in a legacy encoding,
//! or not decoded yet); word diffs work on UTF-8 text, one token class per
//! code point.

/// Shared visual layouts for aligned diff rows.
pub mod layout;

/// Unified patch parsing, hunk headers and diffstat formatting.
pub mod patch;

#[cfg(test)]
mod patch_tests;

use std::{hash::Hash, ops::Range};

use stencil_hash::HashMap;

/// A run of tokens sharing one edit classification, in forward order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
	/// Number of tokens in this run.
	pub count:   u32,
	/// True when this run exists only in the new input.
	pub added:   bool,
	/// True when this run exists only in the old input.
	pub removed: bool,
}

/// Sentinel index for an empty component chain in the Myers arena.
const NO_COMPONENT: u32 = u32::MAX;

/// One link of a path's run chain, newest first, stored in a flat arena.
#[derive(Clone, Copy)]
struct Component {
	/// Tokens in the run.
	count:   u32,
	/// Index of the run before it, or [`NO_COMPONENT`].
	prev:    u32,
	/// New input only.
	added:   bool,
	/// Old input only.
	removed: bool,
}

/// Frontier state for one diagonal: furthest old-position reached plus the
/// component chain head index in the arena.
#[derive(Clone, Copy)]
struct PathState {
	/// Last old-token index consumed (`-1` before the first, `isize::MIN` when
	/// empty).
	old_pos: isize,
	/// Index of the newest run on this path, or [`NO_COMPONENT`].
	last:    u32,
}

impl PathState {
	/// Empty frontier slot (never equal to a live path, whose `old_pos >= -1`).
	const EMPTY: Self = Self { old_pos: isize::MIN, last: NO_COMPONENT };

	/// Whether this slot holds a live path.
	const fn is_some(self) -> bool {
		self.old_pos != isize::MIN
	}
}

/// Extends `path` along its diagonal while tokens match, recording the
/// common run. Returns the new-token position (jsdiff `extractCommon`).
fn extract_common<T: PartialEq>(
	arena: &mut Vec<Component>,
	path: &mut PathState,
	new: &[T],
	old: &[T],
	diagonal: isize,
) -> isize {
	let new_len = new.len() as isize;
	let old_len = old.len() as isize;
	let mut old_pos = path.old_pos;
	let mut new_pos = old_pos - diagonal;
	let mut common = 0u32;
	while new_pos + 1 < new_len
		&& old_pos + 1 < old_len
		&& old[(old_pos + 1) as usize] == new[(new_pos + 1) as usize]
	{
		new_pos += 1;
		old_pos += 1;
		common += 1;
	}
	if common > 0 {
		let id = u32::try_from(arena.len()).expect("Myers diff arena fits u32");
		arena.push(Component { count: common, prev: path.last, added: false, removed: false });
		path.last = id;
	}
	path.old_pos = old_pos;
	new_pos
}

/// Branches from `path` with one added or removed token (jsdiff
/// `addToPath`, which merges into the previous component when the edit kind
/// repeats).
fn add_to_path(
	arena: &mut Vec<Component>,
	path: PathState,
	added: bool,
	removed: bool,
	old_pos_inc: isize,
) -> PathState {
	let component = if path.last == NO_COMPONENT {
		Component { count: 1, prev: NO_COMPONENT, added, removed }
	} else {
		let last = arena[path.last as usize];
		if last.added == added && last.removed == removed {
			Component { count: last.count + 1, prev: last.prev, added, removed }
		} else {
			Component { count: 1, prev: path.last, added, removed }
		}
	};
	let id = u32::try_from(arena.len()).expect("Myers diff arena fits u32");
	arena.push(component);
	PathState { old_pos: path.old_pos + old_pos_inc, last: id }
}

/// The winning component chain as forward-ordered runs.
fn build_runs(arena: &[Component], last: u32) -> Vec<Run> {
	let mut runs = Vec::new();
	let mut cursor = last;
	while cursor != NO_COMPONENT {
		let component = arena[cursor as usize];
		runs.push(Run {
			count:   component.count,
			added:   component.added,
			removed: component.removed,
		});
		cursor = component.prev;
	}
	runs.reverse();
	runs
}

/// Myers O(ND) diff over tokens compared for equality (interned ids, or
/// hashes).
///
/// Replicates jsdiff's default (non-`oneChangePerToken`, no timeout or
/// `maxEditLength`) execution path so the run structure is identical.
pub fn myers_diff<T: PartialEq>(old: &[T], new: &[T]) -> Vec<Run> {
	myers_diff_bounded(old, new, usize::MAX).unwrap_or_default()
}

/// [`myers_diff`] returning `None` past `max_edit` insertions plus
/// deletions (jsdiff `maxEditLength`).
///
/// The work is O((N + M) · D), so a bound keeps two unrelated large inputs
/// from stalling the caller; the frontier grows with edit length up to the
/// bound, not up front by input size.
pub fn myers_diff_bounded<T: PartialEq>(old: &[T], new: &[T], max_edit: usize) -> Option<Vec<Run>> {
	let _diff = tracing::trace_span!("diff", old_lines = old.len(), new_lines = new.len()).entered();
	let old_len = old.len() as isize;
	let new_len = new.len() as isize;
	let max_edit_len = old_len + new_len;
	let limit = max_edit_len.min(isize::try_from(max_edit).unwrap_or(isize::MAX));

	// Seed edit length 0 before allocating the frontier or arena: identical
	// inputs finish with at most one run and no scratch allocations.
	let mut seed_common = 0u32;
	let mut seed_old_pos = -1isize;
	let mut seed_new_pos = -1isize;
	while seed_new_pos + 1 < new_len
		&& seed_old_pos + 1 < old_len
		&& old[(seed_old_pos + 1) as usize] == new[(seed_new_pos + 1) as usize]
	{
		seed_new_pos += 1;
		seed_old_pos += 1;
		seed_common += 1;
	}
	if seed_old_pos + 1 >= old_len && seed_new_pos + 1 >= new_len {
		return Some(if seed_common > 0 {
			vec![Run { count: seed_common, added: false, removed: false }]
		} else {
			Vec::new()
		});
	}
	if limit == 0 {
		return None;
	}

	// Start with a small frontier half-width and double as edit_length grows so
	// small edits in large files avoid allocating O(N + M) frontier slots.
	let mut cap = limit.min(16);
	let mut offset = cap + 1;
	let mut best = vec![PathState::EMPTY; (2 * cap + 3) as usize];
	let mut arena = Vec::with_capacity((cap as usize * 2).max(16));
	let seed_last = if seed_common > 0 {
		arena.push(Component {
			count:   seed_common,
			prev:    NO_COMPONENT,
			added:   false,
			removed: false,
		});
		0
	} else {
		NO_COMPONENT
	};
	best[offset as usize] = PathState { old_pos: seed_old_pos, last: seed_last };

	let mut min_diagonal = isize::MIN;
	let mut max_diagonal = isize::MAX;
	let mut edit_length: isize = 1;
	while edit_length <= limit {
		if edit_length > cap {
			let new_cap = (cap * 2).min(limit);
			let new_offset = new_cap + 1;
			let mut next_best = vec![PathState::EMPTY; (2 * new_cap + 3) as usize];
			let shift = (new_offset - offset) as usize;
			next_best[shift..shift + best.len()].copy_from_slice(&best);
			best = next_best;
			cap = new_cap;
			offset = new_offset;
		}
		let mut diagonal = min_diagonal.max(-edit_length);
		while diagonal <= max_diagonal.min(edit_length) {
			let idx = (diagonal + offset) as usize;
			let remove_path = std::mem::replace(&mut best[idx - 1], PathState::EMPTY);
			let add_path = best[idx + 1];
			let can_add = add_path.is_some() && {
				let add_new_pos = add_path.old_pos - diagonal;
				add_new_pos >= 0 && add_new_pos < new_len
			};
			let can_remove = remove_path.is_some() && remove_path.old_pos + 1 < old_len;
			if !can_add && !can_remove {
				best[idx] = PathState::EMPTY;
				diagonal += 2;
				continue;
			}

			// Branch from the prior path whose old-text position is furthest
			// along, preferring the insertion path on ties (jsdiff order).
			let take_add = !can_remove || (can_add && remove_path.old_pos < add_path.old_pos);
			let mut base_path = if take_add {
				add_to_path(&mut arena, add_path, true, false, 0)
			} else {
				add_to_path(&mut arena, remove_path, false, true, 1)
			};
			let new_pos = extract_common(&mut arena, &mut base_path, new, old, diagonal);
			if base_path.old_pos + 1 >= old_len && new_pos + 1 >= new_len {
				return Some(build_runs(&arena, base_path.last));
			}
			if base_path.old_pos + 1 >= old_len {
				max_diagonal = max_diagonal.min(diagonal - 1);
			}
			if new_pos + 1 >= new_len {
				min_diagonal = min_diagonal.max(diagonal + 1);
			}
			best[idx] = base_path;
			diagonal += 2;
		}
		edit_length += 1;
	}
	None
}

/// Interns tokens as dense ids under exact equality.
pub fn intern<T: Eq + Hash + Copy>(old: &[T], new: &[T]) -> (Vec<u32>, Vec<u32>) {
	intern_by(old, new, |&token| token)
}

/// Interns tokens as dense ids by derived key `key`.
fn intern_by<T, K: Eq + Hash>(
	old: &[T],
	new: &[T],
	mut key: impl FnMut(&T) -> K,
) -> (Vec<u32>, Vec<u32>) {
	/// The id of `k`, assigning the next one on first sight.
	fn assign<K: Eq + Hash>(ids: &mut HashMap<K, u32>, k: K) -> u32 {
		let next = ids.len() as u32;
		*ids.entry(k).or_insert(next)
	}
	let mut ids = HashMap::default();
	ids.reserve(old.len().max(new.len()));
	let old_ids = old
		.iter()
		.map(|token| assign(&mut ids, key(token)))
		.collect();
	let new_ids = new
		.iter()
		.map(|token| assign(&mut ids, key(token)))
		.collect();
	(old_ids, new_ids)
}

/// A joined change value and its edit classification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Change<V> {
	/// Joined token value for this run.
	pub value:   V,
	/// Number of tokens in this run.
	pub count:   u32,
	/// True when this run exists only in the new input.
	pub added:   bool,
	/// True when this run exists only in the old input.
	pub removed: bool,
}

/// Maps runs back to values, taking common-run text from `new_tokens`.
pub fn build_changes<'a, T: ?Sized, V>(
	runs: &[Run],
	old_tokens: &[&'a T],
	new_tokens: &[&'a T],
	join: impl Fn(&[&'a T]) -> V,
) -> Vec<Change<V>> {
	let mut old_pos = 0usize;
	let mut new_pos = 0usize;
	runs
		.iter()
		.map(|run| {
			let count = run.count as usize;
			let value = if run.removed {
				let value = join(&old_tokens[old_pos..old_pos + count]);
				old_pos += count;
				value
			} else {
				let value = join(&new_tokens[new_pos..new_pos + count]);
				new_pos += count;
				if !run.added {
					old_pos += count;
				}
				value
			};
			Change { value, count: run.count, added: run.added, removed: run.removed }
		})
		.collect()
}

/// jsdiff line tokens of UTF-8 text: lines keeping their `\n`.
pub fn line_tokens(text: &str) -> Vec<&str> {
	xutf::lines_str(text, xutf::LineEnds::Lf)
		.map(|line| line.with_end())
		.collect()
}

/// jsdiff line tokens of raw bytes: lines keeping their `\n`.
pub fn line_tokens_bytes(text: &[u8]) -> Vec<&[u8]> {
	xutf::lines::<xutf::Utf8>(text, xutf::LineEnds::Lf)
		.map(|line| line.with_end())
		.collect()
}

/// Myers runs over already split line tokens.
fn diff_line_tokens<T: Eq + Hash + Copy>(old_tokens: &[T], new_tokens: &[T]) -> Vec<Run> {
	let (old_ids, new_ids) = intern(old_tokens, new_tokens);
	myers_diff(&old_ids, &new_ids)
}

/// Myers runs of jsdiff line tokens.
pub fn line_runs(old: &str, new: &str) -> Vec<Run> {
	diff_line_tokens(&line_tokens(old), &line_tokens(new))
}

/// Myers runs of jsdiff line tokens over raw bytes, or `None` past
/// `max_edit` inserted plus removed lines (see [`myers_diff_bounded`]).
pub fn line_runs_bytes(old: &[u8], new: &[u8], max_edit: usize) -> Option<Vec<Run>> {
	let (old_ids, new_ids) = intern(&line_tokens_bytes(old), &line_tokens_bytes(new));
	myers_diff_bounded(&old_ids, &new_ids, max_edit)
}

/// Concatenates string tokens.
fn concat(tokens: &[&str]) -> String {
	tokens.concat()
}

/// Line changes with jsdiff `diffLines` semantics.
pub fn line_changes(old: &str, new: &str) -> Vec<Change<String>> {
	let old_tokens = line_tokens(old);
	let new_tokens = line_tokens(new);
	let runs = diff_line_tokens(&old_tokens, &new_tokens);
	build_changes(&runs, &old_tokens, &new_tokens, concat)
}

/// One hunk of a unified diff; `L` is a body line (`String` or raw bytes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hunk<L = String> {
	/// 1-based first line of the hunk in the old text.
	pub old_start: u32,
	/// Number of old-text lines covered by the hunk.
	pub old_lines: u32,
	/// 1-based first line of the hunk in the new text.
	pub new_start: u32,
	/// Number of new-text lines covered by the hunk.
	pub new_lines: u32,
	/// `+`/`-`/` `-prefixed lines without trailing newlines, plus
	/// `\ No newline at end of file` markers where applicable.
	pub lines:     Vec<L>,
}

/// The unified-diff marker of a missing final newline.
const NO_NEWLINE: &[u8] = b"\\ No newline at end of file";

/// Context lines jsdiff uses when none is given.
const DEFAULT_CONTEXT: usize = 4;

/// jsdiff-compatible unified hunks of two texts (`context` defaults to 4).
pub fn structured_patch_hunks(old: &str, new: &str, context: Option<u32>) -> Vec<Hunk> {
	let old_tokens = line_tokens(old);
	let new_tokens = line_tokens(new);
	let runs = diff_line_tokens(&old_tokens, &new_tokens);
	structured_patch_hunks_from_runs(context, &old_tokens, &new_tokens, &runs)
		.into_iter()
		.map(|hunk| Hunk {
			old_start: hunk.old_start,
			old_lines: hunk.old_lines,
			new_start: hunk.new_start,
			new_lines: hunk.new_lines,
			// Whole UTF-8 tokens behind an ASCII prefix, minus an ASCII `\n`:
			// still UTF-8.
			lines:     hunk
				.lines
				.into_iter()
				.map(String::from_utf8_lossy_owned)
				.collect(),
		})
		.collect()
}

/// A body line: `prefix` then `line`.
fn prefixed(prefix: u8, line: &[u8]) -> Vec<u8> {
	let mut out = Vec::with_capacity(1 + line.len());
	out.push(prefix);
	out.extend_from_slice(line);
	out
}

/// jsdiff-compatible unified hunks from precomputed line runs over line
/// tokens (`&str` or `&[u8]` lines keeping their `\n`); body lines are raw
/// bytes.
pub fn structured_patch_hunks_from_runs<T: AsRef<[u8]> + ?Sized>(
	context: Option<u32>,
	old_tokens: &[&T],
	new_tokens: &[&T],
	runs: &[Run],
) -> Vec<Hunk<Vec<u8>>> {
	/// A change run's lines; a trailing sentinel mirrors jsdiff's pushed
	/// empty change that flushes the final hunk.
	struct ChangeLines<'a, T: ?Sized> {
		/// New input only.
		added:   bool,
		/// Old input only.
		removed: bool,
		/// The run's tokens.
		lines:   &'a [&'a T],
	}
	let context = context.map_or(DEFAULT_CONTEXT, |value| value as usize);
	let mut list: Vec<ChangeLines<'_, T>> = Vec::with_capacity(runs.len() + 1);
	let mut old_pos = 0usize;
	let mut new_pos = 0usize;
	for run in runs {
		let count = run.count as usize;
		let lines: &[&T] = if run.removed {
			let slice = &old_tokens[old_pos..old_pos + count];
			old_pos += count;
			slice
		} else {
			let slice = &new_tokens[new_pos..new_pos + count];
			new_pos += count;
			if !run.added {
				old_pos += count;
			}
			slice
		};
		list.push(ChangeLines { added: run.added, removed: run.removed, lines });
	}
	list.push(ChangeLines { added: false, removed: false, lines: &[] });

	let mut hunks: Vec<Hunk<Vec<u8>>> = Vec::new();
	let mut old_range_start = 0usize;
	let mut new_range_start = 0usize;
	let mut cur_range: Vec<Vec<u8>> = Vec::new();
	let mut old_line = 1usize;
	let mut new_line = 1usize;
	for (i, current) in list.iter().enumerate() {
		if current.added || current.removed {
			// Open a hunk seeded with trailing context from the previous
			// common run.
			if old_range_start == 0 {
				old_range_start = old_line;
				new_range_start = new_line;
				if i > 0 && context > 0 {
					let prev_lines = list[i - 1].lines;
					let take = prev_lines.len().min(context);
					cur_range = prev_lines[prev_lines.len() - take..]
						.iter()
						.map(|line| prefixed(b' ', line.as_ref()))
						.collect();
					old_range_start -= cur_range.len();
					new_range_start -= cur_range.len();
				}
			}
			let marker = if current.added { b'+' } else { b'-' };
			cur_range.extend(
				current
					.lines
					.iter()
					.map(|line| prefixed(marker, line.as_ref())),
			);
			if current.added {
				new_line += current.lines.len();
			} else {
				old_line += current.lines.len();
			}
		} else {
			if old_range_start != 0 {
				if current.lines.len() <= context * 2 && i + 2 < list.len() {
					// A common run small enough to join adjacent hunks.
					cur_range.extend(
						current
							.lines
							.iter()
							.map(|line| prefixed(b' ', line.as_ref())),
					);
				} else {
					// Close the hunk with leading context.
					let context_size = current.lines.len().min(context);
					cur_range.extend(
						current.lines[..context_size]
							.iter()
							.map(|line| prefixed(b' ', line.as_ref())),
					);
					hunks.push(Hunk {
						old_start: old_range_start as u32,
						old_lines: (old_line - old_range_start + context_size) as u32,
						new_start: new_range_start as u32,
						new_lines: (new_line - new_range_start + context_size) as u32,
						lines:     std::mem::take(&mut cur_range),
					});
					old_range_start = 0;
					new_range_start = 0;
				}
			}
			old_line += current.lines.len();
			new_line += current.lines.len();
		}
	}

	// Strip trailing newlines and add "no newline at EOF" markers.
	for hunk in &mut hunks {
		let mut i = 0;
		while i < hunk.lines.len() {
			if hunk.lines[i].last() == Some(&b'\n') {
				hunk.lines[i].pop();
			} else {
				hunk.lines.insert(i + 1, NO_NEWLINE.to_vec());
				i += 1;
			}
			i += 1;
		}
	}
	hunks
}

// ------------------------------------------------------------- word diff

/// jsdiff's word characters (`extendedWordChars`).
const fn is_word_char(ch: char) -> bool {
	matches!(ch as u32,
		0x30..=0x39 // 0-9
		| 0x41..=0x5a // A-Z
		| 0x5f // _
		| 0x61..=0x7a // a-z
		| 0xad
		| 0xc0..=0xd6
		| 0xd8..=0xf6
		| 0xf8..=0x2c6
		| 0x2c8..=0x2d7
		| 0x2de..=0x2ff
		| 0x1e00..=0x1eff)
}

/// JavaScript's `\s` / `String.prototype.trim` whitespace set (`WhiteSpace`
/// + `LineTerminator` productions).
const fn is_js_whitespace(ch: char) -> bool {
	matches!(
		ch as u32,
		0x09 | 0x0a | 0x0b | 0x0c | 0x0d | 0x20 | 0xa0 | 0x1680 | 0x2000
			..=0x200a | 0x2028 | 0x2029 | 0x202f | 0x205f | 0x3000 | 0xfeff
	)
}

/// `s` without leading whitespace.
fn trim_leading_ws(s: &str) -> &str {
	s.trim_start_matches(is_js_whitespace)
}

/// `s` without trailing whitespace.
fn trim_trailing_ws(s: &str) -> &str {
	s.trim_end_matches(is_js_whitespace)
}

/// The leading whitespace of `s`.
fn leading_ws(s: &str) -> &str {
	&s[..s.len() - trim_leading_ws(s).len()]
}

/// The trailing whitespace of `s`.
fn trailing_ws(s: &str) -> &str {
	&s[trim_trailing_ws(s).len()..]
}

/// `s` without surrounding whitespace.
fn js_trim(s: &str) -> &str {
	s.trim_matches(is_js_whitespace)
}

/// Word runs, whitespace runs, or single other code points (jsdiff
/// `tokenizeIncludingWhitespace` with the `u` flag).
fn word_parts(text: &str) -> Vec<&str> {
	if text.is_empty() {
		return Vec::new();
	}
	let mut parts = Vec::with_capacity((text.len() / 3).max(8));
	let mut iter = text.char_indices().peekable();
	while let Some((start, ch)) = iter.next() {
		let mut end = start + ch.len_utf8();
		let same: Option<fn(char) -> bool> = if is_word_char(ch) {
			Some(is_word_char)
		} else if is_js_whitespace(ch) {
			Some(is_js_whitespace)
		} else {
			None
		};
		if let Some(same) = same {
			while let Some(&(at, next)) = iter.peek() {
				if !same(next) {
					break;
				}
				end = at + next.len_utf8();
				iter.next();
			}
		}
		parts.push(&text[start..end]);
	}
	parts
}

/// jsdiff `WordDiff.tokenize`: stitches whitespace runs onto adjacent word
/// or punctuation parts, duplicating interior whitespace into both
/// neighbors. Every resulting token is a contiguous subslice of `text`.
fn word_tokens(text: &str) -> Vec<&str> {
	if text.is_empty() {
		return Vec::new();
	}
	let mut tokens: Vec<&str> = Vec::with_capacity((text.len() / 4).max(8));
	let mut prev_part: Option<(usize, usize, bool)> = None;
	let mut last_range = (0usize, 0usize);
	let mut iter = text.char_indices().peekable();
	while let Some((start, ch)) = iter.next() {
		let mut end = start + ch.len_utf8();
		let is_ws = is_js_whitespace(ch);
		let same: Option<fn(char) -> bool> = if is_word_char(ch) {
			Some(is_word_char)
		} else if is_ws {
			Some(is_js_whitespace)
		} else {
			None
		};
		if let Some(same) = same {
			while let Some(&(at, next)) = iter.peek() {
				if !same(next) {
					break;
				}
				end = at + next.len_utf8();
				iter.next();
			}
		}
		if is_ws {
			if prev_part.is_some()
				&& let Some(last) = tokens.last_mut()
			{
				last_range.1 = end;
				*last = &text[last_range.0..end];
			} else {
				last_range = (start, end);
				tokens.push(&text[start..end]);
			}
		} else if let Some((ps, pe, true)) = prev_part {
			if last_range == (ps, pe)
				&& let Some(last) = tokens.last_mut()
			{
				last_range.1 = end;
				*last = &text[last_range.0..end];
			} else {
				last_range = (ps, end);
				tokens.push(&text[ps..end]);
			}
		} else {
			last_range = (start, end);
			tokens.push(&text[start..end]);
		}
		prev_part = Some((start, end, is_ws));
	}
	tokens
}

/// jsdiff `WordDiff.join`: concatenates, stripping leading whitespace from
/// every token after the first.
fn word_join(tokens: &[&str]) -> String {
	let cap: usize = tokens
		.iter()
		.enumerate()
		.map(|(i, token)| {
			if i == 0 {
				token.len()
			} else {
				trim_leading_ws(token).len()
			}
		})
		.sum();
	let mut out = String::with_capacity(cap);
	for (i, token) in tokens.iter().enumerate() {
		out.push_str(if i == 0 {
			token
		} else {
			trim_leading_ws(token)
		});
	}
	out
}

/// The longest common prefix of `a` and `b`, whole chars, as a slice of `a`.
fn longest_common_prefix<'a>(a: &'a str, b: &str) -> &'a str {
	let len: usize = a
		.chars()
		.zip(b.chars())
		.take_while(|(x, y)| x == y)
		.map(|(ch, _)| ch.len_utf8())
		.sum();
	&a[..len]
}

/// The longest common suffix of `a` and `b`, whole chars, as a slice of `a`.
fn longest_common_suffix<'a>(a: &'a str, b: &str) -> &'a str {
	let len: usize = a
		.chars()
		.rev()
		.zip(b.chars().rev())
		.take_while(|(x, y)| x == y)
		.map(|(ch, _)| ch.len_utf8())
		.sum();
	&a[a.len() - len..]
}

/// Replaces `old_prefix` at the start of `s` with `new_prefix` in place.
fn replace_prefix_in_place(s: &mut String, old_prefix: &str, new_prefix: &str) {
	let cut = if s.starts_with(old_prefix) {
		old_prefix.len()
	} else {
		0
	};
	s.replace_range(..cut, new_prefix);
}

/// Replaces `old_suffix` at the end of `s` with `new_suffix` in place.
fn replace_suffix_in_place(s: &mut String, old_suffix: &str, new_suffix: &str) {
	if s.ends_with(old_suffix) {
		s.truncate(s.len() - old_suffix.len());
	}
	s.push_str(new_suffix);
}

/// jsdiff `maximumOverlap`: the longest prefix of `b` that is also a suffix
/// of `a`, through the KMP failure function over UTF-8 bytes (a valid UTF-8
/// prefix matching a valid UTF-8 suffix always ends on a char boundary).
fn maximum_overlap<'a>(a: &str, b: &'a str) -> &'a str {
	let ab = a.as_bytes();
	let bb = b.as_bytes();
	let end_b = bb.len().min(ab.len());
	if end_b == 0 {
		return "";
	}
	let start_a = ab.len() - end_b;
	let mut stack = [0usize; 64];
	let mut heap = Vec::new();
	let map: &mut [usize] = if end_b <= stack.len() {
		&mut stack[..end_b]
	} else {
		heap.resize(end_b, 0);
		&mut heap
	};
	let mut k = 0usize;
	for j in 1..end_b {
		map[j] = if bb[j] == bb[k] { map[k] } else { k };
		while k > 0 && bb[j] != bb[k] {
			k = map[k];
		}
		if bb[j] == bb[k] {
			k += 1;
		}
	}
	k = 0;
	for &byte in &ab[start_a..] {
		while k > 0 && byte != bb[k] {
			k = map[k];
		}
		if byte == bb[k] {
			k += 1;
		}
	}
	debug_assert!(b.is_char_boundary(k));
	&b[..k]
}

/// jsdiff `dedupeWhitespaceInChangeObjects` (no segmenter): trims
/// whitespace the tokenizer duplicated across a keep/delete/insert
/// boundary, mutating change strings in place.
fn dedupe_whitespace(
	changes: &mut [Change<String>],
	start_keep: Option<usize>,
	deletion: Option<usize>,
	insertion: Option<usize>,
	end_keep: Option<usize>,
) {
	match (deletion, insertion) {
		(Some(del), Some(ins)) => {
			let old_ws_prefix = leading_ws(&changes[del].value);
			let old_ws_suffix = trailing_ws(&changes[del].value);
			let new_ws_prefix = leading_ws(&changes[ins].value);
			let new_ws_suffix = trailing_ws(&changes[ins].value);
			let common_start_len = longest_common_prefix(old_ws_prefix, new_ws_prefix).len();
			let common_end_len = longest_common_suffix(old_ws_suffix, new_ws_suffix).len();
			let new_prefix_len = new_ws_prefix.len();
			let new_suffix_len = new_ws_suffix.len();

			if let Some(start) = start_keep {
				let [start_c, ins_c] = changes
					.get_disjoint_mut([start, ins])
					.expect("distinct change indices");
				let new_prefix = &ins_c.value[..new_prefix_len];
				replace_suffix_in_place(
					&mut start_c.value,
					new_prefix,
					&new_prefix[..common_start_len],
				);
			}
			if let Some(end) = end_keep {
				let [end_c, ins_c] = changes
					.get_disjoint_mut([end, ins])
					.expect("distinct change indices");
				let ins_len = ins_c.value.len();
				let new_suffix = &ins_c.value[ins_len - new_suffix_len..];
				replace_prefix_in_place(
					&mut end_c.value,
					new_suffix,
					&new_suffix[new_suffix_len - common_end_len..],
				);
			}
			if start_keep.is_some() {
				changes[del].value.drain(..common_start_len);
				changes[ins].value.drain(..common_start_len);
			}
			if end_keep.is_some() {
				for idx in [del, ins] {
					let v = &mut changes[idx].value;
					if v.len() >= common_end_len {
						v.truncate(v.len() - common_end_len);
					}
				}
			}
		},
		(None, Some(ins)) => {
			if start_keep.is_some() {
				let ws = leading_ws(&changes[ins].value).len();
				changes[ins].value.drain(..ws);
			}
			if let Some(end) = end_keep {
				let ws = leading_ws(&changes[end].value).len();
				changes[end].value.drain(..ws);
			}
		},
		(Some(del), None) => match (start_keep, end_keep) {
			(Some(start), Some(end)) => {
				let [start_c, del_c, end_c] = changes
					.get_disjoint_mut([start, del, end])
					.expect("distinct change indices");
				let new_ws_full = leading_ws(&end_c.value);
				let full_len = new_ws_full.len();
				let del_ws_start = leading_ws(&del_c.value);
				let del_ws_end = trailing_ws(&del_c.value);
				let start_len = longest_common_prefix(new_ws_full, del_ws_start).len();
				let end_len = longest_common_suffix(&new_ws_full[start_len..], del_ws_end).len();
				replace_suffix_in_place(
					&mut start_c.value,
					new_ws_full,
					&new_ws_full[..full_len - end_len],
				);
				end_c.value.drain(..full_len - end_len);
				del_c.value.drain(..start_len);
				if del_c.value.len() >= end_len {
					del_c.value.truncate(del_c.value.len() - end_len);
				}
			},
			(None, Some(end)) => {
				let overlap_len =
					maximum_overlap(trailing_ws(&changes[del].value), leading_ws(&changes[end].value))
						.len();
				let v = &mut changes[del].value;
				v.truncate(v.len() - overlap_len);
			},
			(Some(start), None) => {
				let overlap_len =
					maximum_overlap(trailing_ws(&changes[start].value), leading_ws(&changes[del].value))
						.len();
				changes[del].value.drain(..overlap_len);
			},
			(None, None) => {},
		},
		(None, None) => {},
	}
}

/// jsdiff `WordDiff.postProcess` under default options.
fn word_post_process(changes: &mut [Change<String>]) {
	let mut last_keep: Option<usize> = None;
	let mut insertion: Option<usize> = None;
	let mut deletion: Option<usize> = None;
	for i in 0..changes.len() {
		if changes[i].added {
			insertion = Some(i);
		} else if changes[i].removed {
			deletion = Some(i);
		} else {
			if insertion.is_some() || deletion.is_some() {
				dedupe_whitespace(changes, last_keep, deletion, insertion, Some(i));
			}
			last_keep = Some(i);
			insertion = None;
			deletion = None;
		}
	}
	if insertion.is_some() || deletion.is_some() {
		dedupe_whitespace(changes, last_keep, deletion, insertion, None);
	}
}

/// Word changes with jsdiff `diffWords` semantics: tokens carry surrounding
/// whitespace, equality ignores it, and whitespace duplicated across change
/// boundaries is deduplicated.
pub fn word_changes(old: &str, new: &str) -> Vec<Change<String>> {
	let old_tokens = word_tokens(old);
	let new_tokens = word_tokens(new);
	// Equality is whitespace-insensitive: intern by trimmed text.
	let (old_ids, new_ids) = intern_by(&old_tokens, &new_tokens, |&token| js_trim(token));
	let runs = myers_diff(&old_ids, &new_ids);
	let mut changes = build_changes(&runs, &old_tokens, &new_tokens, word_join);
	word_post_process(&mut changes);
	changes
}

/// Lines longer than this (bytes) get no [`emphasis`].
const EMPHASIS_MAX_BYTES: usize = 1000;

/// Word-level emphasis of removed line `old` paired with added line `new`,
/// for diff views marking changed words ([`word_changes`] underneath).
///
/// The changed byte ranges of each side, words trimmed (indentation never
/// marked) and adjacent ranges joined over whitespace; `None` when there is
/// nothing to show: identical words, a blank or too long line, or a rewrite
/// keeping under a third of the pair's word bytes (shared punctuation alone
/// pairs nothing; whole-line color says it better than marks everywhere).
pub fn emphasis(old: &str, new: &str) -> Option<[Vec<Range<usize>>; 2]> {
	if old.len() > EMPHASIS_MAX_BYTES
		|| new.len() > EMPHASIS_MAX_BYTES
		|| old.trim().is_empty()
		|| new.trim().is_empty()
	{
		return None;
	}
	let texts = [old, new];
	let mut ranges: [Vec<Range<usize>>; 2] = [Vec::new(), Vec::new()];
	let mut at = [0_usize; 2];
	for change in word_changes(old, new) {
		let word = change.value.trim();
		if word.is_empty() {
			continue;
		}
		let sides: &[usize] = if change.added {
			&[1]
		} else if change.removed {
			&[0]
		} else {
			&[0, 1]
		};
		for &side in sides {
			let text = texts[side];
			let found = text.get(at[side]..)?.find(word)? + at[side];
			let r = found..found + word.len();
			at[side] = r.end;
			if change.added || change.removed {
				let list = &mut ranges[side];
				match list.last_mut() {
					Some(last) if text[last.end..r.start].trim().is_empty() => last.end = r.end,
					_ => list.push(r),
				}
			}
		}
	}
	if ranges.iter().all(Vec::is_empty) {
		return None;
	}
	let [(old_words, old_kept), (new_words, new_kept)] =
		[0, 1].map(|side| word_bytes(texts[side], &ranges[side]));
	(3 * (old_kept + new_kept) >= old_words + new_words).then_some(ranges)
}

/// The bytes of `text` in words (alphanumerics and `_`), and how many of
/// them lie outside `marked` (sorted, disjoint byte ranges).
fn word_bytes(text: &str, marked: &[Range<usize>]) -> (usize, usize) {
	let mut marks = marked.iter().peekable();
	let (mut all, mut kept) = (0, 0);
	for (i, c) in text.char_indices() {
		if !(c.is_alphanumeric() || c == '_') {
			continue;
		}
		while marks.next_if(|m| m.end <= i).is_some() {}
		all += c.len_utf8();
		if marks.peek().is_none_or(|m| m.start > i) {
			kept += c.len_utf8();
		}
	}
	(all, kept)
}

/// The changed byte ranges of two versions of one line, word by word.
///
/// For intra-line highlights: both sides split into word runs, whitespace runs
/// and single other characters (jsdiff's `tokenizeIncludingWhitespace`),
/// diffed exactly, and each side's removed (old) or added (new) tokens
/// merged into ranges; changed tokens separated only by whitespace join
/// into one range. Ranges are on char boundaries, in order.
pub fn word_ranges(old: &str, new: &str) -> (Vec<Range<usize>>, Vec<Range<usize>>) {
	/// Appends `range` to `out`, joining the previous range across a gap of
	/// whitespace in `text`.
	fn push(out: &mut Vec<Range<usize>>, text: &str, range: Range<usize>) {
		if let Some(last) = out.last_mut()
			&& text[last.end..range.start].chars().all(is_js_whitespace)
		{
			last.end = range.end;
			return;
		}
		out.push(range);
	}
	let old_parts = word_parts(old);
	let new_parts = word_parts(new);
	let (old_ids, new_ids) = intern(&old_parts, &new_parts);
	let runs = myers_diff(&old_ids, &new_ids);
	let (mut old_out, mut new_out) = (Vec::new(), Vec::new());
	let (mut o, mut n) = (0usize, 0usize);
	let (mut oi, mut ni) = (0usize, 0usize);
	let bytes = |parts: &[&str]| parts.iter().map(|p| p.len()).sum::<usize>();
	for run in runs {
		let count = run.count as usize;
		if run.removed {
			let len = bytes(&old_parts[oi..oi + count]);
			push(&mut old_out, old, o..o + len);
			o += len;
			oi += count;
		} else if run.added {
			let len = bytes(&new_parts[ni..ni + count]);
			push(&mut new_out, new, n..n + len);
			n += len;
			ni += count;
		} else {
			o += bytes(&old_parts[oi..oi + count]);
			n += bytes(&new_parts[ni..ni + count]);
			oi += count;
			ni += count;
		}
	}
	(old_out, new_out)
}

#[cfg(test)]
mod tests {
	use super::*;

	/// `(value, added, removed)` of each line change.
	fn lines(old: &str, new: &str) -> Vec<(String, bool, bool)> {
		line_changes(old, new)
			.into_iter()
			.map(|change| (change.value, change.added, change.removed))
			.collect()
	}

	/// `(value, added, removed)` of each word change.
	fn words(old: &str, new: &str) -> Vec<(String, bool, bool)> {
		word_changes(old, new)
			.into_iter()
			.map(|change| (change.value, change.added, change.removed))
			.collect()
	}

	#[test]
	fn line_tokens_keep_lf_terminators_and_raw_bytes() {
		assert!(line_tokens("").is_empty());
		assert_eq!(line_tokens("a\r\n\nb\r"), ["a\r\n", "\n", "b\r"]);
		assert_eq!(line_tokens_bytes(b"\xff\r\n\nb\r"), [&b"\xff\r\n"[..], &b"\n"[..], &b"b\r"[..]]);
	}

	#[test]
	fn line_diff_replaces_middle_line() {
		assert_eq!(lines("a\nb\nc\n", "a\nx\nc\n"), vec![
			("a\n".into(), false, false),
			("b\n".into(), false, true),
			("x\n".into(), true, false),
			("c\n".into(), false, false),
		]);
	}

	#[test]
	fn line_diff_treats_missing_trailing_newline_as_distinct() {
		assert_eq!(lines("a\nb", "a\nb\n"), vec![
			("a\n".into(), false, false),
			("b".into(), false, true),
			("b\n".into(), true, false),
		]);
	}

	#[test]
	fn text_and_byte_line_runs_agree() {
		let (old, new) = ("a\nb\nc\nd\n", "a\nx\nc\ny\nd\n");
		assert_eq!(
			line_runs_bytes(old.as_bytes(), new.as_bytes(), usize::MAX),
			Some(line_runs(old, new))
		);
	}

	#[test]
	fn common_runs_take_values_from_new_tokens() {
		let old = String::from("same");
		let new = String::from("same");
		let old_tokens = [old.as_str()];
		let new_tokens = [new.as_str()];
		let changes = build_changes(
			&[Run { count: 1, added: false, removed: false }],
			&old_tokens,
			&new_tokens,
			|tokens| tokens[0].as_ptr(),
		);
		assert_eq!(changes[0].value, new.as_ptr());
		assert_ne!(changes[0].value, old.as_ptr());
		assert_eq!(line_changes(&old, &new)[0].value, new);
	}

	#[test]
	fn structured_patch_marks_missing_eof_newline() {
		let hunks = structured_patch_hunks("a\nb", "a\nc", Some(3));
		assert_eq!(hunks.len(), 1);
		assert_eq!(hunks[0].lines, vec![
			" a",
			"-b",
			"\\ No newline at end of file",
			"+c",
			"\\ No newline at end of file"
		]);
	}

	#[test]
	fn structured_patch_splits_distant_changes_and_joins_near_ones() {
		let text = |edit: &dyn Fn(u32) -> Option<&'static str>| -> String {
			(1..=30)
				.map(|i| edit(i).map_or_else(|| format!("{i}\n"), |s| format!("{s}\n")))
				.collect()
		};
		let old = text(&|_| None);
		let new = text(&|i| match i {
			3 => Some("three"),
			25 => Some("twenty-five"),
			_ => None,
		});
		let hunks = structured_patch_hunks(&old, &new, Some(3));
		assert_eq!(hunks.len(), 2);
		assert_eq!(
			(hunks[0].old_start, hunks[0].old_lines, hunks[0].new_start, hunks[0].new_lines),
			(1, 6, 1, 6)
		);
		assert_eq!(
			(hunks[1].old_start, hunks[1].old_lines, hunks[1].new_start, hunks[1].new_lines),
			(22, 7, 22, 7)
		);
		// Two changes six lines apart share one hunk with context 3.
		let near = text(&|i| match i {
			10 => Some("ten"),
			16 => Some("sixteen"),
			_ => None,
		});
		assert_eq!(structured_patch_hunks(&old, &near, Some(3)).len(), 1);
	}

	#[test]
	fn word_ranges_mark_changed_words_on_each_side() {
		let (old, new) = word_ranges("let total = price * 2;", "let total = cost * 3;");
		assert_eq!(old, [12..17, 20..21]);
		assert_eq!(new, [12..16, 19..20]);
		// Changed words separated by whitespace only form one range.
		let (old, new) = word_ranges("a b c", "a x y");
		assert_eq!((old.len(), new.len()), (1, 1));
		assert_eq!((old[0].clone(), new[0].clone()), (2..5, 2..5));
		assert_eq!(word_ranges("same", "same"), (vec![], vec![]));
	}

	#[test]
	fn emphasis_marks_changed_words_and_skips_rewrites() {
		let [old, new] = emphasis("return foo(a, b);", "return bar(a, b);").expect("a word changed");
		assert_eq!(&"return foo(a, b);"[old[0].clone()], "foo");
		assert_eq!(&"return bar(a, b);"[new[0].clone()], "bar");
		// A reindented line marks its changed word, never the indentation.
		let (o, n) = ("\tcall(a, b);", "\t\tcall(a, c);");
		let [old, new] = emphasis(o, n).expect("a word changed");
		assert_eq!((old.len(), &o[old[0].clone()]), (1, "b"));
		assert_eq!((new.len(), &n[new[0].clone()]), (1, "c"));
		assert_eq!(emphasis("alpha beta", "gamma delta"), None);
		assert_eq!(emphasis("\tui.reconcile(", "\t\tlet reload = Button::new();"), None);
		// Shared punctuation and one shared word do not make a pair.
		assert_eq!(
			emphasis(
				"std::iter::once((self.reload, loading, ())),",
				"IconButton::default().icon(Icon::Refresh).label(tr!(\"browser.reload\"))"
			),
			None
		);
		assert_eq!(emphasis("same", "same"), None);
	}

	#[test]
	fn word_diff_dedupes_boundary_whitespace() {
		assert_eq!(words("foo bar baz", "foo qux baz"), vec![
			("foo ".into(), false, false),
			("bar".into(), false, true),
			("qux".into(), true, false),
			(" baz".into(), false, false),
		]);
	}

	#[test]
	fn word_diff_ignores_whitespace_amounts_in_equality() {
		let changes = word_changes("a  b", "a b");
		assert!(
			changes
				.iter()
				.all(|change| !change.added && !change.removed)
		);
	}

	#[test]
	fn line_runs_preserve_empty_lines() {
		let runs = line_runs("a\n\nb", "a\n\nc");
		let shaped: Vec<(u32, bool, bool)> = runs
			.into_iter()
			.map(|run| (run.count, run.added, run.removed))
			.collect();
		assert_eq!(shaped, vec![(2, false, false), (1, false, true), (1, true, false)]);
	}

	#[test]
	fn multibyte_lines_diff_as_distinct_content() {
		assert_eq!(lines("a\u{e9}\n", "a\u{e8}\n"), vec![
			("a\u{e9}\n".into(), false, true),
			("a\u{e8}\n".into(), true, false),
		]);
	}

	#[test]
	fn word_scan_keeps_astral_symbol_as_one_token() {
		assert_eq!(words("a \u{1f680} b", "a \u{1f681} b"), vec![
			("a ".into(), false, false),
			("\u{1f680}".into(), false, true),
			("\u{1f681}".into(), true, false),
			(" b".into(), false, false),
		]);
	}

	#[test]
	fn bounded_myers_gives_up_past_the_edit_limit() {
		let side = |name: &str| -> String {
			(0..50).fold(String::new(), |mut out, i| {
				use std::fmt::Write as _;
				let _ = writeln!(out, "{name} {i}");
				out
			})
		};
		let (old, new) = (side("old"), side("new"));
		assert_eq!(line_runs_bytes(old.as_bytes(), new.as_bytes(), 99), None);
		let runs = line_runs_bytes(old.as_bytes(), new.as_bytes(), 100).unwrap();
		assert_eq!(runs.len(), 2);
		assert_eq!(runs.iter().map(|r| r.count).sum::<u32>(), 100);
		// Limit 0 succeeds on identical inputs and gives up on any difference.
		assert_eq!(
			myers_diff_bounded(&[1, 2, 3], &[1, 2, 3], 0),
			Some(vec![Run { count: 3, added: false, removed: false }])
		);
		assert_eq!(myers_diff_bounded::<u32>(&[], &[], 0), Some(vec![]));
		assert_eq!(myers_diff_bounded(&[1, 2], &[1, 3], 0), None);
	}

	#[test]
	fn myers_frontier_growth_reconstructs_inputs() {
		// Edit distance well past the initial frontier half-width (16 -> 32 -> 64
		// -> 128).
		let old: Vec<u32> = (0..120).collect();
		let mut new = Vec::new();
		for &v in &old {
			if v % 3 == 0 {
				new.push(1000 + v);
				new.push(2000 + v);
			} else if v % 5 != 0 {
				new.push(v);
			}
		}
		let runs = myers_diff(&old, &new);
		let (mut oi, mut ni) = (0usize, 0usize);
		let (mut rebuilt_old, mut rebuilt_new) = (Vec::new(), Vec::new());
		for run in runs {
			let n = run.count as usize;
			if run.removed {
				rebuilt_old.extend_from_slice(&old[oi..oi + n]);
				oi += n;
			} else if run.added {
				rebuilt_new.extend_from_slice(&new[ni..ni + n]);
				ni += n;
			} else {
				assert_eq!(&old[oi..oi + n], &new[ni..ni + n]);
				rebuilt_old.extend_from_slice(&old[oi..oi + n]);
				rebuilt_new.extend_from_slice(&new[ni..ni + n]);
				oi += n;
				ni += n;
			}
		}
		assert_eq!(rebuilt_old, old);
		assert_eq!(rebuilt_new, new);
	}

	#[test]
	fn word_changes_preserve_both_sides_across_whitespace_boundaries() {
		let long_ws = " \t".repeat(40);
		let long_del_start = format!("drop{long_ws}keep");
		let long_keep = format!("{long_ws}keep");
		let cases = [
			("  alpha  beta  gamma  ", "  alpha  delta  gamma  "),
			("foo   bar", "foo bar"),
			("  removed  kept", "  kept"),
			("kept  removed  ", "kept  "),
			("left  middle  right", "left  right"),
			("left  right", "left  inserted  right"),
			("a\u{00a0}\u{2003}b\u{00a0}c", "a\u{00a0}c"),
			("  only_ws_change  ", "    only_ws_change"),
			("", "  hello  "),
			("   ", "   "),
			(long_del_start.as_str(), long_keep.as_str()),
		];
		for (old, new) in cases {
			let changes = word_changes(old, new);
			let rebuilt_new: String = changes
				.iter()
				.filter(|c| !c.removed)
				.map(|c| c.value.as_str())
				.collect();
			assert_eq!(rebuilt_new, new, "new mismatch for ({old:?}, {new:?})");
		}
		// Deletion at start/end trims overlapping boundary whitespace.
		assert_eq!(words("drop \u{00a0}keep", " \u{00a0}keep"), vec![
			("drop".into(), false, true),
			(" \u{00a0}keep".into(), false, false),
		]);
		assert_eq!(words("keep \u{00a0}drop", "keep \u{00a0}"), vec![
			("keep \u{00a0}".into(), false, false),
			("drop".into(), false, true),
		]);
	}
}
