# Warhead Summary

Rows are limited to `atp_annotated_screen_status == warhead_flagged_exclude_pending_review` and preserve endpoint tiers on every row.
The flag is a structural alert only; no row is adjudicated as intended covalent inhibition or as an assay artifact.

Total flagged rows: 165.
Reported-IC50 flagged rows: 164.

Package covalent/mechanism annotation columns found:
`covalent_warhead`, `covalent_name_flag`.
No package mechanism annotation columns found.

## Counts By Flag Reason

| covalent_warhead | covalent_name_flag | atp_annotated_screen_status | screen_status_note | count |
| --- | --- | --- | --- | ---: |
| acrylamide | 0 | warhead_flagged_exclude_pending_review | (blank) | 158 |
| acrylamide | 1 | warhead_flagged_exclude_pending_review | (blank) | 5 |
| acrylate | 0 | warhead_flagged_exclude_pending_review | (blank) | 2 |

## Counts By Endpoint Tier

| endpoint_origin | count |
| --- | ---: |
| reported IC50 | 164 |
| reported IC50, covalent irreversible (time-dependent) - excluded from reversible core | 1 |

## Counts By Mutation Class

| robichaux_class | count |
| --- | ---: |
| T790M-like-3S | 96 |
| Classical-Like | 69 |
