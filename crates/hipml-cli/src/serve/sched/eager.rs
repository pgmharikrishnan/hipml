// SPDX-License-Identifier: Apache-2.0
//! One looped decode step: the single-sequence engine, one request, no
//! batching.
//!
//! The looped retrofit needs `T-1` extra sets of KV rows and GDN state beside
//! the base ones, plus the workspace-entry and mixer scratch, all of which live
//! in `GpuEngine`. `BatchEngine` holds packed per-slot state with no room for
//! them, so a looped launch serves one request at a time and this is its step.
//! `serve` refuses `--slots` above 1 and `--drafts` above 0 for that reason.

use super::*;

/// Advance the request one token. `Ok(None)` keeps it, `Ok(Some(reason))` is
/// the finish reason for `send_done`, and `Err` fails just this job.
pub fn advance(
    engine: &mut GpuEngine<'_>,
    e: &mut Eager,
    metrics: &Metrics,
) -> Result<Option<&'static str>, String> {
    if let Some(reason) = e.job.cancelled() {
        return Ok(Some(reason));
    }
    // `emitted` counts the ids already handed to the client; the request asked
    // for `max_tokens` of them, the prompt's first id included.
    if e.emitted >= e.job.max_tokens {
        return Ok(Some("length"));
    }
    let id = engine.forward_token_id(e.next, &mut e.st)?;
    if e.job.tx.send(Event::Tokens(vec![id], None)).is_err() {
        return Ok(Some("cancelled"));
    }
    e.next = id;
    e.emitted += 1;
    metrics.update(|s| s.generated_tokens += 1);
    if e.job.stop_ids.contains(&id) {
        return Ok(Some("stop"));
    }
    if e.emitted >= e.job.max_tokens {
        return Ok(Some("length"));
    }
    Ok(None)
}
