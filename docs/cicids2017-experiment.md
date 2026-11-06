# CICIDS2017 chronological experiment specification

Audited 2026-11-06. The raw, machine-specific files are deliberately ignored by Git. Recreate the audit with:

```bash
python scripts/audit_cicids2017.py \
  data/cicids2017/engelen2022/extracted \
  --archive data/cicids2017/engelen2022/CICIDS2017_improved.zip \
  --output results/cicids2017/audit.json
```

## Dataset decision and timestamp checkpoint

The project proposal names original labeled CICIDS2017 flows as its primary data. The official CIC page describes
two different releases: `GeneratedLabelledFlows.zip`, which includes flow identities, addresses, and timestamps,
and `MachineLearningCSV.zip`, which does not include that metadata. The latter is **not usable** for this
chronological study. [Official CICIDS2017 page](https://www.unb.ca/cic/datasets/ids-2017.html)

The original `GeneratedLabelledFlows.zip` remains the canonical provenance reference, but it does not pass the
chronology checkpoint for execution: its timestamps use multiple formats and omit AM/PM. That ambiguity makes
an exact stream order unsupported. This project will not infer order from CSV row position, filenames alone, or
attack schedules.

The selected chronological input is therefore the timestamped, traceable **CICIDS2017 improved release** published
by Liu, Engelen, Lynar, Essam, and Joosen. It is a corrected recreation of the original flows and labels—not a
claim that the original release itself is chronologically clean. Its documentation publishes the correction and
labeling logic, including UTC start/end constraints for attack flows.
[Release and documentation](https://intrusion-detection.distrinet-research.be/CNS2022/),
[CICIDS2017-specific labeling logic](https://intrusion-detection.distrinet-research.be/CNS2022/CICIDS2017.html).

This is an explicit, necessary departure from treating the untouched original release as the executable
chronological corpus. Any later result using the original release may be reported only as a non-chronological
reference unless the publisher supplies unambiguous timestamps.

## Retrieved artifact and exact files

Source ZIP: `https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/CICIDS2017_improved.zip`.
Retrieved 2026-11-06; archive integrity passed `unzip -t`.

| Artifact | Rows | SHA-256 |
|---|---:|---|
| `CICIDS2017_improved.zip` | — | `97fdb91d339e2d8cf5627f981b831e5e7e400b981c58181c451a38fd03c48883` |
| `monday.csv` | 371,624 | `51fe5dc962626efb4ae70dce0303072fb780da0932822b651202ee9c2fbc1aff` |
| `tuesday.csv` | 322,078 | `e2a0a5b631dfc6b455cc9f9a88b944110637d70a7f74171473925f76f38b6b0c` |
| `wednesday.csv` | 496,641 | `bf46c5f3c792e8817381f724511229569606918eaf07ac986d7a2592b6341bc2` |
| `thursday.csv` | 362,076 | `78a4d11eaf473d099e30e71ddb01e0f38218e844c0a9cdd36602145d674af482` |
| `friday.csv` | 547,557 | `ebd499e6f23bd59f9cb81bec28178491b02b925fa5640a24215c9437d79482d0` |

The five files share the same 91-column schema with no duplicate or inconsistent column names. The release has
2,099,976 rows. This count identifies the exact downloaded release; it should not be substituted for row counts
reported for another CICIDS2017 CSV distribution.

### Timestamp verification

`Timestamp` parses as dated ISO timestamps for every row: zero parse failures and zero records whose date conflicts
with the daily filename. The measured UTC ranges are Monday 11:55:58–20:01:34, Tuesday 11:53:44–20:00:30,
Wednesday 11:42:42–20:10:14, Thursday 11:59:00–20:04:36, and Friday 11:59:50–20:02:40 (all 2017-07 dates
corresponding to their file). The correction documentation ties attack intervals to UTC timestamps.

The daily files are **not already sorted**: the audit found 937,776 adjacent timestamp reversals across them.
The stream will be formed by parsing `Timestamp` as UTC and stable-sorting globally by
`(timestamp_utc, source_file, id)`. `source_file` and `id` are deterministic tie breakers only; neither is a
model input. No sequence will be inferred from raw row order.

## Quality audit

| Check | Finding | Planned handling |
|---|---|---|
| Missing values | None in the downloaded release | No blanket missing-value row drop is justified. |
| Invalid numeric text | None in the 82 proposed numerical/model features | Reject a future input whose audit differs. |
| Infinities | 5 `Flow Bytes/s` and 5 `Flow Packets/s` values (the same five rows) | After the chronological split, replace only `±inf` with missing and fit imputation on the training portion only. Preserve the raw files. |
| Exact full flow-record duplicates | None after excluding generated `id` | Do not deduplicate raw records merely because of this audit. |
| Repeated predictive vectors | 384,764 rows (18.322%) repeat an 82-feature vector after metadata/labels are excluded; 1,715,212 unique vectors remain | Do not remove them yet. Decide and pre-register any deduplication policy before comparing random and chronological protocols. |
| Label quality | Corrected release includes 26 non-benign labels; 11,979 flows have a nonnegative attempted-category code | Preserve raw `Label` and `Attempted Category`; do not use either as a feature. |
| Original-release issues | The correction authors report errors in capture processing, documentation, and labels | Cite both original and corrected releases; treat conclusions as specific to this corrected timestamped version. |

`Attempted Category` is `-1` for 2,087,997 rows and nonnegative for 11,979 rows. Its separate categories are
labeling metadata, so it is excluded from the model even though it is retained in the raw audit. The corrected
release authors recommend a different handling for attempted traffic in some settings; the primary binary mapping
below follows this project’s explicit rule instead.

## Prediction task

The unit of prediction is a completed bidirectional flow. After stripping label whitespace:

```text
y = 0  if Label == "BENIGN"
y = 1  otherwise
```

Thus every documented non-benign label, including labels suffixed `- Attempted`, maps to `1`. The original label
string is retained only for retrospective family, error, and per-chunk analyses; it is never passed to a model.
There are 1,582,566 benign (75.361%) and 517,410 attack (24.639%) flows under this mapping.

| Source label | Rows |
|---|---:|
| `BENIGN` | 1,582,566 |
| `Botnet` | 736 |
| `Botnet - Attempted` | 4,067 |
| `DDoS` | 95,144 |
| `DoS GoldenEye` | 7,567 |
| `DoS GoldenEye - Attempted` | 80 |
| `DoS Hulk` | 158,468 |
| `DoS Hulk - Attempted` | 581 |
| `DoS Slowhttptest` | 1,740 |
| `DoS Slowhttptest - Attempted` | 3,368 |
| `DoS Slowloris` | 3,859 |
| `DoS Slowloris - Attempted` | 1,847 |
| `FTP-Patator` | 3,972 |
| `FTP-Patator - Attempted` | 12 |
| `Heartbleed` | 11 |
| `Infiltration` | 36 |
| `Infiltration - Attempted` | 45 |
| `Infiltration - Portscan` | 71,767 |
| `Portscan` | 159,066 |
| `SSH-Patator` | 2,961 |
| `SSH-Patator - Attempted` | 27 |
| `Web Attack - Brute Force` | 73 |
| `Web Attack - Brute Force - Attempted` | 1,292 |
| `Web Attack - SQL Injection` | 13 |
| `Web Attack - SQL Injection - Attempted` | 5 |
| `Web Attack - XSS` | 18 |
| `Web Attack - XSS - Attempted` | 655 |

## Common feature contract

All methods—static model, experience replay, and SSF—will receive exactly the same 82 retained CICFlowMeter
features. `Protocol` is retained as a generic transport-flow descriptor; it is available from the flow itself.

Excluded columns are:

```text
id, Flow ID, Src IP, Src Port, Dst IP, Dst Port, Timestamp, Label, Attempted Category
```

This excludes labels and label-derived metadata, row IDs, flow IDs, addresses, service ports, and capture time.
The first six are identities or capture-specific shortcuts, and `Timestamp` would directly expose the attack
schedule. No IP, port, day, time-of-day, file name, or row position may be restored as a feature later.

All retained quantities are CICFlowMeter flow summaries: duration; packet, byte, header, flag, rate, inter-arrival,
active/idle, bulk, subflow, and TCP-window statistics. Many—including total duration, rate, packet-length totals,
and active/idle summaries—are known only after the final packet. Therefore this study is **completed-flow
detection**, not detection at flow start or early packet-level intrusion prevention. This availability constraint
will be stated wherever results are reported.

