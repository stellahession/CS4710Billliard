# Agent flags and assumptions

Open issues, assumptions and simplifications for the AI agent. Each entry says what it
affects and what's needed. Update this file as things are resolved.

Status: **OPEN** (needs action) · **ASK** (needs a teammate's decision) · **SLIDES** (accepted
simplification, to state in the presentation) · **DONE**

---

## Open / to tune

### Noise levels may be too harsh — OPEN
- **What:** With perfect aim the ideal shot pots ~95% (40 random tables, real physics), but an aim
  error of only 0.2° drops that to ~40% and 0.5° to ~20%.
- **Affects:** success % and expected values for every skill. Advanced (σ 0.25°) will miss often;
  Beginner (σ 1.5°) may almost never pot, so every Beginner shot can look equally bad.
- **Action:** once `recommend.py` works, measure success rates per skill on the fixtures and tune
  `skills` in `agent/config.py`. Real-world target: Beginner pots easy shots maybe 50–70%,
  Advanced 85–95%.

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

### Potting an opponent's ball scores −0.5 — OPEN
- **What:** an extra weight, `w_opponent_ball`, not in the original plan.
- **Affects:** slightly discourages shots likely to sink the opponent's balls.
- **Action:** keep or set to 0; confirm with Nik.

## Teammate decisions

### Side pockets accept any approach angle — ASK Todd
- **What:** physics pockets a ball whenever its centre gets within `POCKET_R` (6 cm) of the pocket
  point, so a ball rolling almost parallel to the rail still drops in the side pocket. On a real
  table it would rattle out.
- **Affects:** the agent may recommend shallow side-pocket shots that wouldn't work in reality.
- **Action:** ask Todd whether physics should reject shallow side-pocket entries. If not, the
  agent could filter them, or list it under SLIDES.

### `Recommendation` has no ghost-ball field — ASK Stella
- **What:** `core/state.py`'s `Recommendation` stores the shot, target and pocket, but not the
  ghost-ball point.
- **Affects:** the app has to recompute the ghost ball to draw it.
- **Action:** either the app recomputes it (using `agent.candidates.ghost_ball`) or the team agrees
  a `core/` change.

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
- **Physics never re-spots the cue ball** after a scratch; the agent just scores a scratch as a foul.
