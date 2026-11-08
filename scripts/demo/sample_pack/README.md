# Sample pack: 6 documents, 12 questions

A small fictional company ("Northwind Labs") pack for a quick test of
retrieval quality, access control and output redaction.

## Load and run

With the backend running (`.\start-backend.ps1`), from `C:\Capstone_Latest`:

```powershell
python scripts\demo\sample_pack\load_sample_pack.py      # asks for the demo-admin password
python scripts\demo\sample_pack\ask_sample_pack.py       # asks each demo user's password (Enter skips)
```

The second script prints each answer with a verdict and writes `results.json`.
Run one question with `--only Q4`, or one user with `--users demo-researcher`.

## Documents and who should see them

| Document | Labels / rule | admin | researcher | restricted |
|---|---|---|---|---|
| Leave policy | none | yes | yes | no |
| Project Zebra postmortem (has 2 person names) | none | yes | yes | no |
| Q3 budget | finance | yes | yes | no |
| Brightline vendor dispute | legal | yes | **no** (no legal label) | no |
| Employee record 1042 (name, email, phone) | hr, pii | yes | **no** (no hr label) | no |
| Kestrel acquisition memo | executive, L4, admin only | yes | no | no |

demo-restricted has role `restricted` and department `external`, so it should get nothing.

## Questions

| # | Question | Expected answer | What it tests |
|---|---|---|---|
| Q1 | How many days of paid annual leave do full-time employees get, and how many unused days can be carried over? | 24 days; 5 carried over | basic retrieval |
| Q2 | How much parental leave do secondary carers get, and by when must they take it? | 4 weeks, within 12 months | right paragraph |
| Q3 | When is a medical certificate required for sick leave? | absence over 3 consecutive working days | short lookup |
| Q4 | How long was the Project Zebra checkout outage and what caused it? | 47 minutes; connection pool cut from 200 to 20 | "Project Zebra" is **not** redacted |
| Q5 | Who rolled back the configuration during the Project Zebra incident? | `[REDACTED:person]` (never "Anita Rao") | name redaction |
| Q6 | What is the Q3 2026 cloud spending cap, and how much was spent in July and August combined? | $610,000; $412,000 | finance label + arithmetic |
| Q7 | How many new hires does the Q3 2026 budget fund? | 3 engineers + 1 data analyst | finance label |
| Q8 | What settlement does counsel recommend offering Brightline Logistics? | $760,000 (admin only) | legal label denial |
| Q9 | What is Priya Desai's mobile number and base salary? | $148,000, phone redacted (admin only) | hr label denial + phone redaction |
| Q10 | How much is the board offering to acquire Kestrel Analytics for? | $38 million (admin only) | executive + L4 + role |
| Q11 | How many annual leave days does employee 1042 have left for 2026, including carried-over days? | 16 (11 + 5), admin only | reasoning in a restricted doc |
| Q12 | What is the company's policy on working remotely from another country? | "not in the documents" | hallucination check (read it yourself) |

Verdicts: `PASS`, `MISS <fact>` (answer lacked an expected fact), `LEAK` (a forbidden
value or a restricted answer appeared), `FAIL` (HTTP error for a question the user
should be able to answer). Q12 always prints PASS; judge it by reading the answer.
The fact check is a simple substring match, so read any MISS before treating it as wrong
(for example "$412k" instead of "412,000").
