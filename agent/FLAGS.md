# Agent flags and assumptions

Open issues, assumptions and simplifications for the AI agent. Each entry says what it
affects and what's needed. Update this file as things are resolved.

Status: **OPEN** (needs action) · **ASK** (needs a teammate's decision) · **SLIDES** (accepted
simplification, to state in the presentation) · **DONE**

---

## Open / to tune

### Noise levels look reasonable — re-check later — OPEN
- **What:** A fixed aim error of 0.2° drops potting to ~40%, which looked too harsh. But with
  random (bell-curve) noise, measured on 40 random tables (20 noisy tries per shot):

  | Skill | Easy | Medium | Hard |
  |---|---|---|---|
  | Beginner | 67% | 32% | 17% |
  | Intermediate | 83% | 46% | 26% |
  | Advanced | 100%* | 75% | 46% |

  Easy = cut < 30° and cue + object travel < 1 m; hard = cut > 50° or travel > 2 m; else medium.
  These buckets are only for this check; the agent itself never labels shots.
  \*98.6% with 300 tries per shot; the 100% was a small-sample effect.
- **Action:** re-check once `recommend.py` works, and tune `skills` in `agent/config.py` if the
  recommendations look too bold or too timid.

### Optional "blunder" chance — LATER
- **What:** Noise is a smooth bell curve, so big mistakes (miscue, lifting up) almost never
  happen; Advanced pots ~98.6% of easy shots, maybe a bit high.
- **Option:** give each skill a small chance (e.g. Beginner 5%, Intermediate 3%, Advanced 1%) of
  an error ~3x its normal size. One extra setting per skill in `agent/config.py`.
- **Action:** revisit during tuning if recommendations look too bold.

### Position weights are guesses — OPEN
- **What:** 0.2 / 0.35 / 0.5 (Beginner / Intermediate / Advanced) in `agent/config.py`.
- **Affects:** how much each skill level values a good leave for the next shot.
- **Action:** tune together with noise so the skill levels pick different shots on some tables.

### Aim offsets changed from the plan — SLIDES
- **What:** The plan varied each shot by turning the cue ±0.5°. Measured on 40 random tables
  (real physics, no noise), those shots potted only ~20% (the dead-on shot: 95%), so most
  candidates were wasted. They're replaced by **pocket offsets** ("cheating the pocket"): send the
  target to the pocket centre and to a spot each side, half way to the edge of the usable opening,
  worked out per shot (about ±1.5 cm for corners, ±5 cm for side pockets).
- **Result:** offset shots pot ~93% (centre 95%). Each pair now gives up to 3 spots × 3 powers.
- **Affects:** `pocket_offset_frac` in `agent/config.py` (0 turns it off).
- **Note:** offsets move the cue ball's resting spot only modestly (median 4 cm, top quarter
  12 cm or more), while changing power moves it a median 26 cm. Power is the main position
  control; offsets are fine-tuning.

### Near-ties can flip with the search seed — PARTLY FIXED
- **What:** when two shots have almost the same expected value (e.g. +1.18 vs +1.15), the
  random draws decide which one wins, so a different `seed` can give a different pick.
- **Measured** (24 random tables: 12 full, 12 with 3+3 balls; 3 skills × 3 seeds):

  | Final-round samples | Beginner same pick on 3 seeds | Intermediate | Advanced | Avg time | Max |
  |---|---|---|---|---|---|
  | 40 | 15/24 | 18/24 | 22/24 | ~1.2 s | ~3 s |
  | 120 | 19/24 | 20/24 | 21/24 | 2.1 s | 4.9 s |

- **Done:** `stage2_samples` raised from 40 to 100.
- **Remaining:** many flips are genuine near-ties (either shot is fine for the player), so the
  "skills pick different shots" statistic stays noisy. **Experiments should use ≥3 seeds per
  table** and report how stable each pick is.

### Skill levels choose differently, mostly for position — RESULT
- Same measurement: the three skills' majority picks differ on **10/24 tables**. In **7 of those
  10**, Advanced's pick leaves the cue ball in a better spot for the next shot than Beginner's,
  which is the intended behaviour (beginners take the safer pot, advanced players play for
  position).
- Average success of the recommended shot: full tables Beginner 40%, Intermediate 63%,
  Advanced 91%; few balls left 20% / 34% / 68%.
- Noise levels and position weights kept as they are; the data supports them.
- Slide wording: "skill levels choose differently on about 40% of tables, mostly to get better
  cue-ball position." Re-check with Stella's larger experiment before quoting.

### Potting an opponent's ball scores −0.5 — OPEN
- **What:** an extra weight, `w_opponent_ball`, not in the original plan.
- **Affects:** slightly discourages shots likely to sink the opponent's balls.
- **Action:** keep or set to 0; confirm with Nik.

## Teammate decisions

### Spin may be added to physics — WATCH (Todd)
- **What:** Todd's physics PR (#11) says spin "will be considered next sprint".
- **Affects:** spin would most likely add fields to `Shot` in `core/state.py`. The agent would
  then need to generate spin options in `candidates.py`, add spin error in `noise.py`, and
  describe spin in `explain.py`. Until then, the agent's no-spin assumption matches physics.
- **Action:** ask Todd to post in the group chat before changing `Shot`; with the Dec 3 deadline,
  keeping spin as a "future extension" in the slides is probably safer.

### Side pockets accept any approach angle — ASK Todd
- **What:** physics pockets a ball whenever its centre gets within `POCKET_R` (6 cm) of the pocket
  point, so a ball rolling almost parallel to the rail still drops in the side pocket. On a real
  table it would rattle out.
- **Affects:** the agent may recommend shallow side-pocket shots that wouldn't work in reality.
- **Action:** ask Todd whether physics should reject shallow side-pocket entries. If not, the
  agent could filter them, or list it under SLIDES.

### App: show the explanation and the ghost ball — ASK Stella
- **What:** the agent now provides `explain(rec, skill)` (`agent/explain.py`) and
  `ghost_point(state, rec)` (`agent/recommend.py`).
- **Affects:** the Beginner text says "aim the cue ball at the shaded circle", which only makes
  sense if the app draws the ghost ball there.
- **Action:** in `app/app.py`, show `explain(rec, skill)` under the recommended shot and draw a
  shaded circle (radius `BALL_R`) at `ghost_point(state, rec)`. Use the same `skill` the user
  picked. (This replaces the earlier "no ghost-ball field" item: no `core/` change is needed.)

### Pocket and place names follow the app's picture — ASK Stella / SLIDES
- **What:** explanations say "top-right corner", "near the bottom rail", etc. in the app's
  horizontal table picture. Vision rotates the portrait phone screenshot onto that picture, so
  on the phone the same pocket is in a different place ("top-right" in the app is the top-left
  pocket on the phone).
- **Affects:** a player reading the text while looking at their phone could aim at the wrong
  pocket.
- **Action:** the app should show the explanation next to its own drawing (it already draws the
  shot), and say the directions refer to that picture. Mention it in the slides.

### Ball numbers from screenshots aren't the printed numbers — DONE (agent side)
- **What:** vision only detects a ball's type, and numbers the balls within each group in scan
  order. So the ball the app calls "solid 3" may be any solid on the real table.
- **Done:** `explain` no longer uses colours; it says the type, the app's number and where the
  ball is, e.g. "the solid 3 (near the top-left corner)".
- **Action (Stella):** the app's drawing colours balls by id, so with screenshots its colours can
  differ from the game's too. Consider drawing solids/stripes in one colour each from
  screenshots, or say so in the app.

### Fixtures are all hard shots — ASK Stella
- **What:** both fixtures are long cuts with ~2 m of total travel. `straight_shot.json` puts the
  cue and ball 3 in a line across the middle of the table, but no pocket is on that line, so
  the shot is really a ~33° cut into a corner 1.2 m away. Success is only 6–35% at every skill.
- **Affects:** demos and experiments only show hard-shot behaviour; the "easy shot vs better
  position" trade-off between skill levels never shows up on them.
- **Action:** ask Stella for (1) a truly straight-in short shot (cue, ball and pocket in line,
  ball ~0.5 m from the pocket), (2) a medium shot, (3) the "skill_split" table: a short easy
  shot with bad position next to a long thin cut with great position.

### Alternatives can show a low success % — by design
- Alternatives are ranked by expected value, so when every option is poor the "least bad" one
  may show ~0%. Kept on purpose: it's realistic and tells the player the table is tough.

## Repo / workflow

### Branch is based on `physics-mvp` — OPEN
- **What:** `ai-agent-mvp` was branched from `origin/physics-mvp`, since physics isn't in `main`
  yet.
- **Affects:** a PR to `main` will include Todd's commits until his PR is merged. Physics updates
  need a `git rebase origin/physics-mvp`.
- **Action:** ask Todd to merge `physics-mvp` when he's done; then rebase onto `main`.

### No push access to the repo — OPEN
- **What:** Nik's GitHub account can't push to `stellahession/CS4710Billliard`.
- **Action:** Stella adds Nik as a collaborator with write access (Settings → Collaborators).

## Simplifications for the slides — SLIDES
- **No spin / English / throw.** Out of scope per `CLAUDE.md`; physics is a no-spin model. Power is
  the main way to control cue-ball position.
- **One shot of look-ahead** plus a position heuristic (how easy the best next shot is), not a full
  multi-shot search.
- **No ball-in-hand** after a foul and no "a ball must hit a rail after contact" rule.
- **Execution noise is Gaussian** on aim angle and power, with σ chosen per skill (assumed, not
  measured from real players).
- **No opponent modelling.** A missed shot scores 0; the agent doesn't consider what it leaves
  for the opponent (out of scope per `CLAUDE.md`).
- **Simplified 8-ball rules** (`agent/rules.py`): called pocket only for the 8; open table takes
  the called ball's group; on an open table with no solids or stripes left, the 8 is legal
  (screenshots don't tell us the groups).
- **Physics never re-spots the cue ball** after a scratch; the agent just scores a scratch as a foul.
