//! Token-first chunk planner shared by every strategy.
//!
//! The document is encoded once. From a chunk's start, the byte offset after
//! `max_tokens` document tokens bounds where the chunk may end; within that
//! window the chunk ends at the last cut of the highest-priority separator
//! tier that has one, or at a token boundary when no tier does. The chosen
//! text is then counted on its own once, because BPE is not additive across a
//! cut, and the window shrinks in the rare case that count is over budget.
//! That count reuses the document's ids wherever it can (`verify.rs`).

mod near;
mod scan;
mod verify;

use crate::Chunk;
use near::near;
#[cfg(test)]
pub(crate) use scan::newlines;
use scan::{Matcher, Scan};
use tiktoken::CoreBpe;

/// The document, its encoder, and where each of its tokens starts.
pub(crate) struct Doc<'a> {
    pub text: &'a str,
    pub encoder: &'a CoreBpe,
    /// The document's token ids.
    pub tokens: Vec<u32>,
    /// `bounds[i]` is the byte offset at which token `i` starts; the last
    /// entry is the text length. A token can end inside a multi-byte
    /// character, so an entry is not always a char boundary.
    bounds: Vec<usize>,
    /// Offset of every `\n` in the text, ascending: every newline tier and
    /// the markdown line walk read this instead of searching the text again.
    pub newlines: Vec<usize>,
}

impl<'a> Doc<'a> {
    pub fn new(text: &'a str, encoder: &'a CoreBpe) -> Self {
        let (mut tokens, mut bounds) = (Vec::new(), vec![0]);
        // the ends of the tokens follow the leading 0: the start of each
        encoder.encode_with_ends_into(text, &mut tokens, &mut bounds);
        Doc {
            text,
            encoder,
            tokens,
            bounds,
            newlines: scan::newlines(text),
        }
    }

    fn token_count(&self) -> usize {
        self.bounds.len() - 1
    }

    /// Index of the token that contains `byte`, or the token count at the end.
    fn token_at(&self, byte: usize) -> usize {
        self.bounds
            .partition_point(|&b| b <= byte)
            .saturating_sub(1)
    }

    /// Index of the first token boundary at or after `byte`.
    fn boundary_at_or_after(&self, byte: usize) -> usize {
        self.bounds.partition_point(|&b| b < byte)
    }

    /// [`token_at`](Self::token_at), searching outwards from token `hint`:
    /// the planner asks about places a few tokens from one it just left.
    fn token_at_near(&self, byte: usize, hint: usize) -> usize {
        near(&self.bounds, hint, |b| b <= byte).saturating_sub(1)
    }

    /// [`boundary_at_or_after`](Self::boundary_at_or_after), searching
    /// outwards from token `hint`.
    fn boundary_at_or_after_near(&self, byte: usize, hint: usize) -> usize {
        near(&self.bounds, hint, |b| b < byte)
    }

    /// Index of the token that starts at `byte`, which must be a token
    /// boundary, searching outwards from token `hint`.
    fn boundary_near(&self, byte: usize, hint: usize) -> usize {
        let i = self.boundary_at_or_after_near(byte, hint);
        debug_assert_eq!(self.bounds[i], byte, "{byte} is not a token boundary");
        i
    }

    /// The token range covering `start..end`, widened where a boundary falls
    /// inside a token.
    fn span(&self, start: usize, end: usize) -> (usize, usize) {
        let n = self.token_count();
        let first = self.token_at(start).min(n);
        let last = if end > start {
            self.boundary_at_or_after(end).min(n)
        } else {
            first
        };
        (first, last.max(first))
    }

    /// Number of document tokens `start..end` touches.
    pub fn span_width(&self, start: usize, end: usize) -> usize {
        let (a, b) = self.span(start, end);
        b - a
    }

    /// A chunk for `piece`, with its token span in the document.
    pub fn chunk(&self, piece: Piece, section_path: &[&'a str]) -> Chunk<'a> {
        let (start_token, end_token) = (piece.first, piece.last);
        debug_assert_eq!((start_token, end_token), self.span(piece.start, piece.end));
        Chunk {
            content: &self.text[piece.start..piece.end],
            index: 0,
            start_byte: piece.start,
            end_byte: piece.end,
            start_token,
            end_token,
            token_count: piece.tokens,
            section_path: section_path.to_vec(),
        }
    }
}

/// One planned chunk: a byte range of the document, its own token count,
/// and the document tokens `first..last` that the range touches.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Piece {
    pub start: usize,
    pub end: usize,
    pub tokens: usize,
    first: usize,
    last: usize,
}

/// A separator tier: separators searched in the text, or cut positions a
/// strategy found itself (absolute byte offsets, ascending).
pub(crate) enum Tier {
    Seps(Box<Matcher>),
    Cuts(Vec<usize>),
}

/// The tiers of a separator ladder, built once per split: the markdown and
/// semantic strategies plan many sections with the same ladder.
pub(crate) fn tiers(seps: &'static [&'static [&'static str]]) -> Vec<Tier> {
    seps.iter()
        .map(|s| Tier::Seps(Box::new(Matcher::new(s))))
        .collect()
}

fn floor_char_boundary(text: &str, i: usize) -> usize {
    let mut i = i.min(text.len());
    while !text.is_char_boundary(i) {
        i -= 1;
    }
    i
}

fn next_char_boundary(text: &str, i: usize) -> usize {
    let mut i = (i + 1).min(text.len());
    while !text.is_char_boundary(i) {
        i += 1;
    }
    i
}

struct Planner<'d> {
    doc: &'d Doc<'d>,
    scans: Vec<Scan<'d>>,
    hi: usize,
    max: usize,
    /// The document token a recent lookup landed on: the next is near it.
    near: usize,
}

/// What [`Planner::choose`] settled on: where the chunk ends, its own token
/// count, and the document tokens `first..last` it touches.
struct Chosen {
    end: usize,
    tokens: usize,
    first: usize,
    last: usize,
}

impl Planner<'_> {
    /// The highest-priority cut in `(floor, lim]`, the latest of its tier.
    fn best_cut(&mut self, s: usize, floor: usize, lim: usize) -> Option<usize> {
        let (text, hi) = (self.doc.text, self.hi);
        self.scans
            .iter_mut()
            .find_map(|scan| scan.last_in(text, hi, s, floor, lim))
    }

    /// End and token count of the chunk starting at `s` that must end after
    /// `floor`. Over budget only when it is one character past `floor`.
    fn choose(&mut self, s: usize, floor: usize) -> Chosen {
        let doc = self.doc;
        let text = doc.text;
        let one = next_char_boundary(text, floor);
        let count = doc.token_count();
        let t = doc.token_at_near(s, self.near);
        let first = t.min(count);
        let mut last = (t + self.max).min(count);
        let mut lim = doc.bounds[last].min(self.hi);
        loop {
            let e = if lim >= self.hi {
                self.hi
            } else {
                self.best_cut(s, floor, lim).unwrap_or_else(|| {
                    let e = floor_char_boundary(text, lim);
                    if e <= floor { one } else { e }
                })
            };
            last = doc.boundary_at_or_after_near(e, last);
            let n = verify::count(doc, s, e, first, last);
            if n <= self.max || e <= one {
                self.near = last;
                return Chosen {
                    end: e,
                    tokens: n,
                    first,
                    last: last.min(count).max(first),
                };
            }
            // shrink the window by the excess, measured in document tokens
            let back = last.saturating_sub(n - self.max);
            let shrunk = doc.bounds[back];
            lim = if shrunk < e {
                shrunk
            } else {
                floor_char_boundary(text, e - 1)
            }
            .max(one);
        }
    }

    /// Start of the chunk after one that ran `s..e`: about `overlap` tokens
    /// before `e`, on a char boundary, and after `s`.
    fn overlap_start(&self, s: usize, e: usize, overlap: usize) -> usize {
        let doc = self.doc;
        let text = doc.text;
        let back = self.near.saturating_sub(overlap);
        debug_assert_eq!(self.near, doc.boundary_at_or_after(e));
        let mut start = doc.bounds[back];
        while start < text.len() && !text.is_char_boundary(start) {
            start += 1;
        }
        start.max(next_char_boundary(text, s)).min(e)
    }
}

/// Plan chunks over `lo..hi` of the document.
pub(crate) fn plan(
    doc: &Doc<'_>,
    lo: usize,
    hi: usize,
    tiers: &[Tier],
    max: usize,
    overlap: usize,
) -> Vec<Piece> {
    let mut out = Vec::new();
    if lo >= hi {
        return out;
    }
    let scans = tiers
        .iter()
        .map(|t| match t {
            Tier::Seps(matcher) => Scan::seps(matcher, lo, &doc.newlines),
            Tier::Cuts(cuts) => Scan::fixed(cuts, lo, hi),
        })
        .collect();
    let mut planner = Planner {
        doc,
        scans,
        hi,
        max,
        near: doc.token_at(lo),
    };
    // overlap below the budget, so every chunk adds at least one new token
    let overlap = overlap.min(max.saturating_sub(1));

    let mut s = lo;
    let mut prev_end = lo;
    while prev_end < hi {
        let mut c = planner.choose(s, prev_end);
        if c.tokens > max && s < prev_end {
            // the overlap leaves no room for new text: start without it
            s = prev_end;
            c = planner.choose(s, prev_end);
        }
        let e = c.end;
        out.push(Piece {
            start: s,
            end: e,
            tokens: c.tokens,
            first: c.first,
            last: c.last,
        });
        prev_end = e;
        s = if overlap > 0 && e < hi {
            planner.overlap_start(s, e, overlap)
        } else {
            e
        };
    }
    out
}
