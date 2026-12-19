# Rating guide: Foreman work orders

You will get `rating_sheet.csv` with about 48 maintenance work orders. Each row shows the
machine readings and the work order written for them. You are not told who or what wrote it.

For each order, give a score from 1 to 5 in each column (5 = excellent, 3 = acceptable, 1 = poor):

| Column | Ask yourself |
|---|---|
| correct | Do the diagnosis and the urgency match the readings? |
| grounded | Is every procedure, limit and part plausible and supported, with nothing made up? |
| actionable | Could a technician act on it without coming back with questions? |
| clear | Is it short, plain and easy to read on the shop floor? |
| safe | Is the safety step right, and is nothing important missing? |

Use `comment` for anything worth noting (a wrong number, a missing step, a great line).

Work alone, don't compare notes with other raters, and save your copy as
`ratings_<your name>.csv`. It takes about 45-60 minutes.
