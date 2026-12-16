# The staging texts in this folder are superseded (2026-12-16)

`RFC_ISSUE.md`, `ISSUE_DRAFT.md` and `PR_BODY.md`, and the checks in `verify_rfc.py` that bind
them, describe the October proposal. That proposal had four commits on `9af748a`, including the VV10
component.

After the rebase onto upstream `c878f63`:
- The VV10 component was withdrawn (`../relevance/`).
- The proposal is three commits on `mixed-precision-upstream-novv10-on-c878f63`.
- Upstream's new AI policy asks that discussion and PR text be written by the contributor, not
  generated.

So the current notes live in the engine repository instead: `docs/upstream/RFC-DRAFT-mixed-precision.md`
and `docs/upstream/PR-DRAFT-mixed-precision.md`. The old texts stay here unedited as history.
`verify_rfc.py` is expected to fail against them now, and is not part of the posting checklist any
more. The evidence checkers (`native/verify_native.py`, `verify_aggregates.py` and
`relevance/verify_relevance.py`) are.
