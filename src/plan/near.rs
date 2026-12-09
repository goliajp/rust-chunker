//! A sorted search that starts from a guess.

/// `bounds.partition_point(pred)`, found by doubling steps away from `hint`
/// and a binary search of the last step: a few probes when the answer is
/// near `hint`, and never more than twice a plain search.
pub(super) fn near(bounds: &[usize], hint: usize, pred: impl Fn(usize) -> bool) -> usize {
    let n = bounds.len();
    let hint = hint.min(n);
    let (mut lo, mut hi) = (hint, hint);
    let mut step = 1;
    if hint < n && pred(bounds[hint]) {
        // the answer is after `hint`
        lo = hint + 1;
        loop {
            hi = (lo + step).min(n);
            if hi == n || !pred(bounds[hi - 1]) {
                break;
            }
            lo = hi;
            step *= 2;
        }
    } else {
        // the answer is at or before `hint`
        while lo > 0 {
            lo = hi.saturating_sub(step);
            if pred(bounds[lo]) {
                lo += 1;
                break;
            }
            hi = lo;
            step *= 2;
        }
    }
    lo + bounds[lo..hi].partition_point(|&b| pred(b))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn near_is_partition_point_from_any_hint() {
        for n in 0..40usize {
            // repeated values too: a boundary can repeat only at the ends,
            // but the search must not care
            let bounds: Vec<usize> = (0..n).map(|i| i * 3 / 2).collect();
            for byte in 0..=n * 3 / 2 + 1 {
                for hint in 0..=n + 2 {
                    assert_eq!(
                        near(&bounds, hint, |b| b <= byte),
                        bounds.partition_point(|&b| b <= byte),
                        "{n} {byte} {hint}"
                    );
                    assert_eq!(
                        near(&bounds, hint, |b| b < byte),
                        bounds.partition_point(|&b| b < byte),
                        "{n} {byte} {hint}"
                    );
                }
            }
        }
    }
}
