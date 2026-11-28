# Audit records

The current [validation](followup-validation-2026-11-28.json), [review completion](review-iterations-thanos-2026-11-28.json), and [raw-data retention](review-iterations-retention-2026-11-28.json) records remain plain JSON.
The [objective data](alignment-objective-2026-11-28.json) supports the saved MSE/KL report.

The [history archive](audits/history-2026-11-28.tar.gz) holds 31 earlier audit receipts, byte-for-byte, from commit `c25ff51`.
These include environment, execution, selection, numerical checks, training checks, preservation checks, and review findings.
Its `MANIFEST.json` lists each original path, size, and SHA-256 hash.
Old paths inside retained receipts refer to these archive members. Extract the archive to restore that layout.
No training code, result publication, frozen selection, or figure moved.

Archive SHA-256: `00e2c802e1cbdb27d1c0f3d28e780c5db534a821625e99a7085bbfb2db14d10f`.
The archive is 44,537 bytes; its 31 source receipts total 164,751 bytes.

## Read a record

Run these commands from the repository root.

```sh
# List all records.
tar -tzf experiments/audits/history-2026-11-28.tar.gz

# Read the independent original-results audit.
tar -xOzf experiments/audits/history-2026-11-28.tar.gz \
  experiments/results-audit-2026-11-27.json

# Read the final checks on refits, teacher copies, masks, and selections.
tar -xOzf experiments/audits/history-2026-11-28.tar.gz \
  experiments/review-iterations-final-record-checks-2026-11-28.json
```

## Restore the original layout

```sh
audit_dir=$(mktemp -d)
tar -xzf experiments/audits/history-2026-11-28.tar.gz -C "$audit_dir"
```

The older full numeric and training audit files remain beside this archive in `experiments/audits/`.
The compact verifiers do not need these historical receipts. They read the published results directly.
