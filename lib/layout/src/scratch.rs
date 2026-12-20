//! Reusable per-pass scratch buffers for block, flex and grid layout.
//!
//! Each layout algorithm runs recursively over a tree of containers. Keeping a
//! LIFO pool per buffer kind lets every nesting depth reuse its own backing
//! allocation across siblings and across frames without borrowing across
//! [`crate::LayoutTree::layout_child`].

use crate::{
	absolute::Candidate,
	block::BlockItem,
	flex::FlexItem,
	geometry::{InBothAbsAxis, Line},
	grid::{GridItem, GridTrack, Placement},
};

/// Maximum nesting depth kept per pool.
const MAX_POOL_DEPTH: usize = 64;
/// Maximum heap capacity (bytes) kept for any single pooled buffer so a one-off
/// oversized container does not stay pinned in RSS.
const MAX_POOL_BYTES: usize = 4 << 20;

/// Reusable scratch pools owned by the host and exposed via
/// [`crate::LayoutTree::scratch`].
#[derive(Default)]
pub struct Scratch {
	flex_items:      Vec<Vec<FlexItem>>,
	block_items:     Vec<Vec<BlockItem>>,
	abs_candidates:  Vec<Vec<Candidate>>,
	grid_items:      Vec<Vec<GridItem>>,
	grid_placements: Vec<Vec<InBothAbsAxis<Line<Placement>>>>,
	grid_tracks:     Vec<Vec<GridTrack>>,
}

impl Scratch {
	/// Pops a cleared [`FlexItem`] buffer from the pool, or returns an empty
	/// one.
	pub(crate) fn take_flex_items(&mut self) -> Vec<FlexItem> {
		self.flex_items.pop().unwrap_or_default()
	}

	/// Returns a [`FlexItem`] buffer to the pool for reuse.
	pub(crate) fn give_flex_items(&mut self, mut buf: Vec<FlexItem>) {
		give(&mut self.flex_items, &mut buf);
	}

	/// Pops a cleared [`BlockItem`] buffer from the pool, or returns an empty
	/// one.
	pub(crate) fn take_block_items(&mut self) -> Vec<BlockItem> {
		self.block_items.pop().unwrap_or_default()
	}

	/// Returns a [`BlockItem`] buffer to the pool for reuse.
	pub(crate) fn give_block_items(&mut self, mut buf: Vec<BlockItem>) {
		give(&mut self.block_items, &mut buf);
	}

	/// Pops a cleared [`Candidate`] buffer from the pool, or returns an empty
	/// one.
	pub(crate) fn take_abs_candidates(&mut self) -> Vec<Candidate> {
		self.abs_candidates.pop().unwrap_or_default()
	}

	/// Returns a [`Candidate`] buffer to the pool for reuse.
	pub(crate) fn give_abs_candidates(&mut self, mut buf: Vec<Candidate>) {
		give(&mut self.abs_candidates, &mut buf);
	}

	/// Pops a cleared [`GridItem`] buffer from the pool, or returns an empty
	/// one.
	pub(crate) fn take_grid_items(&mut self) -> Vec<GridItem> {
		self.grid_items.pop().unwrap_or_default()
	}

	/// Returns a [`GridItem`] buffer to the pool for reuse.
	pub(crate) fn give_grid_items(&mut self, mut buf: Vec<GridItem>) {
		give(&mut self.grid_items, &mut buf);
	}

	/// Pops a cleared grid placement buffer from the pool, or returns an empty
	/// one.
	pub(crate) fn take_grid_placements(&mut self) -> Vec<InBothAbsAxis<Line<Placement>>> {
		self.grid_placements.pop().unwrap_or_default()
	}

	/// Returns a grid placement buffer to the pool for reuse.
	pub(crate) fn give_grid_placements(&mut self, mut buf: Vec<InBothAbsAxis<Line<Placement>>>) {
		give(&mut self.grid_placements, &mut buf);
	}

	/// Pops a cleared [`GridTrack`] buffer from the pool, or returns an empty
	/// one.
	pub(crate) fn take_grid_tracks(&mut self) -> Vec<GridTrack> {
		self.grid_tracks.pop().unwrap_or_default()
	}

	/// Returns a [`GridTrack`] buffer to the pool for reuse.
	pub(crate) fn give_grid_tracks(&mut self, mut buf: Vec<GridTrack>) {
		give(&mut self.grid_tracks, &mut buf);
	}
}

/// Clears `buf` and keeps it in `pool` when it has bounded heap capacity and
/// `pool` has room.
fn give<T>(pool: &mut Vec<Vec<T>>, buf: &mut Vec<T>) {
	buf.clear();
	let bytes = buf.capacity().saturating_mul(size_of::<T>());
	if bytes > 0 && bytes <= MAX_POOL_BYTES && pool.len() < MAX_POOL_DEPTH {
		pool.push(std::mem::take(buf));
	}
}
