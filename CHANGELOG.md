# Changelog: soccer system (decntai1/soccer)

## 2026-12-04 bandit: a new target gets a pick
- Slips asked at 5x and 10x (5 Dec): arm_stats only listed targets already graded (plus 3/6/9), so no bandit pick.
  arm_stats(con, targets) now adds the asked targets; a new target starts from the prior (the book's margin).
- 1 Dec graded (23 games, 5 of 16 slips won, 25.73 back). 4 Dec re-priced on the 17:05 captures and the slips
  rebuilt before the 17:30 kick-offs (Sheffield Utd v West Ham added).
- selftest: 69 checks (new check fails without the change).

## 2026-12-01 slips: legs only from a game's newest capture
- 1 Dec re-captured at 11:54 (boards of 30 Nov 19:36 already priced). The re-price keeps rows that are legs of
  existing slips; the rebuild of the slips then deleted those slips and picked 2 such stale rows again (book-9x: Luton
  -0 @1.25; stats-9x: Huddersfield-Stevenage corners under 12.5), prices no longer on the board.
- fresh(): leg_pool, statedge_pool and unders_pool take only rows of the game's newest capture. 5 stale rows cleared.
- selftest: 68 checks (new check fails with the filter off).

## 2026-11-30 slips: no double chances; weekend graded; out-of-sample check of the 28-29 Nov rules
- Weekend 26-29 Nov graded from football-data (64 games, 33 slips: 10 won, 40.39 back).
- Out of sample (the 64 new games) vs in sample (the first 89), slip-range legs: FT goal unders +0.3% (was +3.4%);
  second-half goal unders -4.4% (was +4.7%: the 29 Nov half rule did NOT hold; kept, since all other half legs were
  -4.4% too and worse before); statistics with model > book+5 -5.6% (was -14.3%); double chances -7.7% (was -8.1%).
- Double chances are the one result that held: leg_pool drops type DC for every strategy. 1 Dec slips rebuilt
  before kick-off.
- selftest: 67 checks.

## 2026-11-29 slips: half legs only as second-half goal unders
- 29 Nov stats-9x lost only on "draw or Pisa, first half" @1.20 (Arezzo led at the break; model 77% vs book 79%).
- First 89 graded games, slip-range legs (book 60-90%), goal and result markets by half: four filters compared in
  sample. Second-half goal unders only: won 83.2% vs book 75.9%, +4.7% a leg, positive in both 20-22 Nov (+5.1%) and
  24 Nov on (+4.1%); everything else by half: -6.3% a leg (first-half team-total overs -33.5%, first-half "no draw"
  double chances -14.1%). half_ok(): leg_pool and statedge_pool keep a half leg only if it is a second-half game or
  team goal under. In-sample on 89 games: tested by the ledger from here on. Sunday's slips not rebuilt (games live).
- selftest: 66 checks (new check fails with the filter off).

## 2026-11-28 slips: new arm "unders" (full-time goal-total unders)
- Over the first 89 graded games (27,205 rows), slip-range legs (book 60-90%): full-time goal unders won 82.4% where the
  book said 77.4% (630 rows, +3.4% per leg), the only group above the book. Statistics legs where the model is more than
  5 points above the book did worst (corners: won 57% vs book 69%). Not significant on 89 games: tested as an arm.
- unders_pool(): FT TOTAL unders, book 60-90%, price >= 1.15, one line per game (least margin). ARMS now book, stats,
  votes, statedge, unders; bandit 2 samples them all. Sunday 29 Nov slips rebuilt before any kick-off.
- selftest: 65 checks.

## 2026-11-28 price: in-play captures skipped; slip legs survive a re-price
- Saturday was re-captured 1-2 minutes before the 15:00 kick-offs. newest_captures() now skips a capture taken during
  the game (2 minutes to 3 hours after kick-off by its file time): in-play prices are never priced. A file dated days
  later is a copy that lost its time, not in-play, and is used.
- A re-price deleted every open row of a game before inserting the new board. One leg of Saturday's stats-6x (Bromley v
  Burton under 12.5 corners) was gone from the closing board: its slip would have become ungradable. Rows that are slip
  legs are now never deleted by a re-price. Saturday's slips (built before any kick-off) were kept as they were.
- soccer_fake.py: simulated boards carry a capture time an hour before kick-off (os.utime), like a real capture.
- selftest: 64 checks. Not covered by a test: the slip-leg survival (checked on the real Saturday ledger: 0 legs lost).

## 2026-11-26 price: a game in no fixture list is built from its board
- Friday's boards (27 Nov) came before football-data put Friday in fixtures.csv: 4 games NOT MATCHED. New
  board_fixtures(): when a board matches no fixture, both teams are matched to current-season teams of one league
  (best >= 0.72, runner-up 0.08 behind, else nothing) and the fixture is built from the board with fd_id over the
  football-data names, the id their results file will give the game, so grading finds it. All 4 matched correctly.
- Midweek 24-25 Nov graded from football-data (28 games). Quarter-line half losses checked by hand against the scores.
- selftest: 63 checks (new check fails with the fallback off).

## 2026-11-25 price: the newest capture wins by file time, and replaces the game's board
- A second capture of the same day (25 Nov, 07:19 and 07:23, file names _0719/_0723) sat next to the previous day's
  (_1140). The newest was picked by file NAME, so yesterday's 11:40 beat today's 07:23. newest_captures() now orders
  by file time (unzip keeps the capture time; copy with cp -p), name only as a tie-break.
- Re-pricing a game deletes its open rows first: a newer capture replaces the whole board, so no row of an older
  capture stays open beside it.
- selftest: 62 checks.

## 2026-11-24 slips: no legs football-data cannot grade
- First live boards with the API gone (28 games, 24-25 Nov): all matched from fd_fixtures.csv (negative ids), all 132
  teams mapped, priced as before.
- Two slips held a first-half corners leg (book-9x 24 Nov, book-7legs 25 Nov): football-data has no statistics by half,
  so those slips could never have been graded. New gradable(): on a game known only from football-data, leg_pool and
  statedge_pool drop player markets, statistics by half and booking points. Removed 7 such legs on 24 Nov, 2 on 25 Nov.
- selftest: 61 checks (new check fails with the filter off).

## 2026-11-23 fix: football-data fixtures file read as an API table
- data/soccer_fd_fixtures.csv matched the pattern soccer_*_fixtures.csv: the ingest's shrink guard crashed on it
  (ValueError: Usecols ... has_events, season) and load_tables would have mixed it into the fixtures.
- Renamed to data/fd_fixtures.csv; both patterns now only match a four-digit season (soccer_2026_fixtures.csv) or
  soccer_all_*. Delete data/soccer_fd_fixtures.csv from the repo (harmless if left: no longer matched).
- selftest: 60 checks (new: a stale fd fixtures file in data/ during a blocked ingest; fails on the old code).

## 2026-11-23 ingest: rejected key is a clean stop
- Since 2026-11-23 the API answers {"token": "Error/Missing application key"} (key no longer valid after the suspension). The ingest now stops cleanly on it (API KEY REJECTED) like on the suspension, so runs stay green and grading uses football-data.co.uk.
- selftest: 59 checks.

## 2026-11-22 workflow: commits signed as github-actions[bot]
- The commit step used soccer-bot@users.noreply.github.com, which GitHub credits to whoever owns the account "soccer-bot". Now GitHub's own Actions bot identity.

## 2026-11-22 football-data.co.uk fallback (API-Football account suspended)
- The API answered every call with "Your account is suspended". soccer_ingest.py now treats that as a clean stop
  (prints API ACCOUNT BLOCKED, builds the tables from what it has, exits 0) instead of a traceback.
- soccer_system.load_tables fills from football-data.co.uk every game the API has no result for, from the first day
  the API holds onwards: score, half-time score and full-time team statistics (shots, on target, corners, fouls,
  yellows, reds). Games the API never listed get a negative fixture id: played ones from the season files, coming ones
  from fixtures.csv, so boards are still matched and priced. The API wins whenever it has the game.
- Graded from football-data: 1X2, DC, DNB, BTTS, CS, goal totals and team totals (FT, H1, H2), AH, EH, corners, cards,
  shots and shots on target over/under and 1X2, corner handicap (all full time). Cards = yellows + reds; each red widens
  the count by one either way (second-yellow rules) and a line that could flip is held back.
- Not graded from football-data (kept open): player markets, statistics by half, booking points, goal timing.
- soccer_bandit.py download also fetches fixtures.csv and writes data/soccer_fd_fixtures.csv (our six divisions).
- Pricing unchanged (old and new code price Sunday's boards identically): MODEL_VERSION stays soccer-0.2.
- selftest: 58 checks (5 new: blocked ingest, fixtures.csv matching, grading from football-data, player/half rows
  open, card rule).

## 2026-11-22 workflow: ingest log committed
- Ingest and lineups output is written to results/ingest-<date>_<HHMM>.txt and committed every run, failed or not, so a failure can be read from the repo.

## soccer-0.2, 2026-11-21: statistics markets and team profiles
- New markets read, priced and graded: corners 1X2, cards 1X2, shots 1X2 and shots-on-target 1X2 (which team has
  more; "Szöglet 1X2", "Büntetőlapok 1X2", "1X2 kapura / kaput eltaláló lövések száma"), and player booked ("Lapok",
  line 0.5). Still not read: race to N corners (no corner times in the data), player booked incl. substitute.
- Cards 1X2 is graded only when the result is the same under every unconfirmed card rule (second yellow, bench).
- Model: the 1X2 statistics markets and the corner handicap priced from the two teams' negative-binomial counts;
  fouls fitted per team (football-data HF/AF, API team stats); player booked from cards per 90 x expected minutes.
- `teams`: a profile per team this season (corners, cards, shots, on target, fouls; for and against; home, away,
  last 6), written to data/soccer_<season>_team_profiles.csv.
- `statedge` slip strategy: statistics legs only, priced 1.5-2.1, where the team model rates the leg above the book;
  ranked by the model's view of value. Stated chance stays the book's (weight 0 until the record says otherwise).
  Built for every target and for `--legs 7`; graded like all slips; bandit 2 has it as an arm.
- Report: statistics markets book vs model vs happened, team over-lines by team, the statedge legs' record.
- The book's margin on the statistics markets (real boards, 21-22 Nov): 8-10% on totals, 12-16% on the 1X2 ones.
- MODEL_VERSION soccer-0.2: Saturday and Sunday re-priced; Friday stays graded under 0.1 and out of the weights.
- Selftest: 53 checks.

## soccer-0.1, 2026-11-21: first real matchday graded
- Friday 20 Nov: all 5 games fetched by the 23:41 UTC run (API-Football free plan) with events, lineups, team and
  player statistics; the three sanity checks passed on all 5 (goals = score, player goals + own goals = team goals,
  half-time score = goals to minute 45). First proof that the free plan serves our six leagues' match detail.
- 1,597 of 1,647 read rows graded. Not graded: 50 first-half corner lines (no corner counts by half in the data).
- Both Friday 3x paper slips lost.
- Hand check of five results against match reports: not done yet. Report numbers stay hidden until it is.
- Workflow: the repo's `soccer.yml` was overwritten with the NCAAB workflow on 2026-11-21 10:43 UTC by mistake
  and restored the same day.

## 2026-11-20: board reader fitted to real vegas.hu boards
- Fitted on 50 real boards (all six leagues). All 50 games matched to their API fixtures.
- Fixed: every market was listed twice on the page under one id (now read once). The plus sign in "(+0,75)" and
  "2+ gólt szerez" was taken for a combination bet. A board for another sport (NBA) in the folder is skipped.
- Real wording: "Hendikep" (the data's line is the home line on both sides), "Hendikep 1X2" (head start a:b),
  "Szöglet hendikep" (corner handicap), "Pontos végeredmény", "Büntetőlapok száma", shots "(Rendes játékidő)",
  "Gólszerző" with Bármikor / 1. gólszerző / Utolsó per player, "Hány gólt szerez?", "<team> gólt szerez".
- Never read: combination markets (93% of a board's rows), odd/even, ranges, offsides, red cards, last scorer,
  first-or-last scorer, super-sub scorer.
- Team matching: initials ("MK Dons" = Milton Keynes Dons) and "a team plays once a day" (one certain name + date).
- Model history: older API seasons no longer leak in (2,836 stale 2024 games were used twice). The model sits
  0-5 points from the book on average by league; its weight stays 0 until held-out games give it t > 2.
- Slips: `--legs N` builds slips of exactly N legs; legs print their kick-off time. Workflow builds 3x / 6x / 9x
  and 7-leg paper slips.
- Selftest: 50 checks, 43 of them wordings copied from real boards.

## 2026-11-20: free-plan ingest
- Tested with the user's key: the free plan refuses `season=2025/2026` and `ids=`, and allows `date=` only for
  D-1 / D / D+1. `fixtures?id=` for a current-season game in that window works and carries all four detail blocks.
- Ingest per run: 3 date calls, then 1 call per finished game of our six leagues (about 55 on a busy Saturday).
  A game whose day leaves the window unfetched is lost for good and listed as LOST. Two runs a day (05:23 and
  23:41 UTC) so one failure loses nothing.
- History before the first run comes from football-data.co.uk: 877 games this season, all six leagues with shots,
  corners, cards and half-time scores (referee only England). Written to `data/soccer_2026_played_fd.csv` each run.
- football-data team names are mapped to API team ids by results where both hold a game and by name otherwise.
- League ids 40/41/42/79/136/141 confirmed in live responses.

## 2026-11-19: first build from SOCCER_MODEL_SPEC.md
- `soccer_ingest.py` (API-Football), `soccer_model.py` (Dixon-Coles, negative-binomial counts, referee factor,
  player rates), `soccer_system.py` (board reader, odds-ratio de-margining, one-way cap 1/odds/1.03, model weight 0
  until t > 2 over games, settlement incl. quarter lines and void for 0 minutes, slips, four-vote filter, bandit 2,
  report), `soccer_bandit.py` (bandit 1 backtest on football-data closing prices), selftest on a simulated world.
- Work split decided with the user: GitHub fetches data only; boards are sent to the chat as one zip per day and
  pricing, slips and grading run there; the ledger travels as `soccer_handoff.zip`.
