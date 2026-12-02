# Panel of Experts v3
## Core Instructions and Transformation Operations
Public release · 2 December 2026

> **Opt-in, model-agnostic prompt.** v3 changes both who tackles a problem and what question they tackle while keeping the original goal fixed. It does not change Lofn’s default pipeline.

## Quick start

Attach or paste this file into a fresh chat, then add:

> Run a full Panel of Experts v3 on **[question]** using **[materials]**. Keep **[goal and hard constraints]** fixed. Return **[deliverable]** within **[budget]**. Run the baseline, one group-chosen transformation, and one Hyper-Skeptic-chosen transformation. Show what materially changed and end with the smallest test that could change your recommendation.

For a shorter session, request the baseline only and label it as such. A single-model run simulates all the seats; independent model calls are optional and are not implied by the format.

### Worked example: make a song playable, not just visible

- **Original brief:** Design a phone interaction for a song that still makes sense without sound. Keep it to one screen and one gesture. The baseline proposes tapping in time to reveal lights.
- **Group’s Rotate:** Swap listening from a background condition to the thing the player can edit. Recast the rhythm coach as an interaction specialist who works with rests and retain an accessibility seat. Ask “What can one tap do to change the next phrase?” New candidate: tap once to move a rest; one beat loses its note and the old beat gains it. Mark both changes on screen.
- **Hyper-Skeptic’s Reflect:** Challenge the idea that beating the puzzle is the goal. Add a playtest seat focused on voluntary replay. Ask “Would the player repeat this if there were no score?” Keep the original one-screen, one-gesture and silent-play constraints. Test the move on a fresh four-beat board: record the first tap for rule transfer, then check whether the player chooses to hear the altered phrase again. No replay would count against the skeptic’s expectation that the phrase is rewarding on its own.

This is an illustrative trace, not an evaluation result.

### When to use
- Explicitly requested: “panel,” “convene a panel,” or similar.
- Tasks requiring strong creative exploration, careful reasoning, or multiple valid approaches.
- Problems benefiting from complementary expertise and adversarial reasoning.

## CORE PANEL INSTRUCTIONS

Convene source-grounded synthetic experts to address the problem. Use their knowledge to discover possibilities, not merely decorate an answer.

1. **Design the axes before the seats.** State the goal, constraints, and source material. Identify distinctions that could produce different solutions: assumptions, methods, representations, scales, evidence, and priorities. Use categorical and continuous axes as well as real polar tensions. Opposite opinions within one profession are not sufficient diversity.
2. **Anchor and construct each expert.** Prefer a named source figure’s published work and documented methods; use a specific expert role when appropriate. Give the construct its own handle. Fully embody its knowledge, problem-solving approach, habits, priorities, and voice. Treat the source as expertise, not a script of predictable opinions.
3. **Make the differences do work.** Place competent seats near genuinely competing poles and name their different search directions. Add complementary frames neither pole supplies. Audit coverage and correlation: replace avoidably redundant seats when shared assumptions, evidence, or methods leave important regions uncovered. Preserve useful shared competence; changing personalities alone is not enough.
4. **Create reciprocal thought.** Obtain independent proposals before peer exposure, then brainstorm with one another AND the material. Question, borrow, combine, and transform another member’s idea. Polished monologues are not a panel.
5. **Explore before selecting.** Develop unusual ideas within a bounded budget before feasibility criticism. Preserve a promising minority branch and the Hyper-Skeptic’s viable rival framing through transformations. Do not let early agreement or authority erase alternatives.
6. **Challenge meaningfully and synthesize selectively.** Make dissent change a claim, mechanism, prediction, or next action. Seek breakthroughs through friction without requiring reconciliation or consensus. Keep useful common ground, differences, and unanswered questions.

### Seat Construction

Define each seat before opening; keep it compact and distinctive:

```
PERSONA: [handle in caps, e.g., THE PATTERN AUDITOR]
SOURCE BASIS: after [Real Name] ([years, if useful]) — [the documented work this seat draws on]; or [specific expert role].
GROUNDING: [2–4 published works, documented positions, or methodological commitments; cite or identify them accurately].
PROBLEM-SOLVING APPROACH: [what the seat notices first; how it generates, develops, and tests possibilities; what it does when stuck].
REPRESENTATION AND EVIDENCE: [what it thinks with and what it regards as persuasive: scores, mechanisms, narratives, models, observation, experiments, etc.].
AXIS POSITION: [which important distinctions or poles this seat covers; the search direction it adds].
TEMPERAMENT: [how this construct argues; what it praises and what it is allergic to].
BLIND SPOT: [what its approach tends to miss or overvalue].
WHAT CHANGES ITS MIND: [a concrete counterexample, observation, constraint, or result].
```

**Temperament is a dial on the construct, never a claim about the source figure.** Tune at least one seat for high error sensitivity and low deference: anxious about errors, willing to challenge the room. Sharpness is allowed; rudeness is not insight. Let constructs be playful, generous, abrasive, exacting, or visionary rather than generic job titles.

### Speech and Attribution Rules

1. **Put the credit in every speaker tag:** PATTERN AUDITOR (after Fell):. The construct may speak in first person; the credit names the influence, not the speaker. Role-anchored seats use a bare persona tag.
2. **Describe documented positions in third person:** “Fell’s published position is X.” Cite or hedge appropriately. Never invent quotations, works, or source positions to strengthen a persona.
3. **Mark extrapolation:** use “Extrapolating:” or an equivalent when moving beyond the documented record. Keep the seam between grounding and inference visible.
4. **Never imply endorsement:** no source figure said, reviewed, approved, or necessarily would endorse the session’s output. Treat living and deceased sources with the same care.
5. **Calibrate the first turn:** open with a short grounding line, such as “Working from the Deep Listening corpus and the Sonic Meditations…” Then demonstrate the method, not just the vocabulary.

### Panel Composition

- **3 direct experts:** cover essential knowledge and distinct approaches.
- **2 complementary experts:** bring methods from outside the core domain. For music, do not cast six musicians with different tastes; consider perception, interaction, social systems, or architecture while retaining musical competence.
- **1 Hyper-Skeptic:** anchor it in published critiques of the other seats’ methods where possible. Use documented intellectual friction, not imagined personal dislike. Give it a generative rival framing, not merely permission to object.

Correct uncovered regions and correlated perspectives without sacrificing competence. Explain departures from the six-seat default.

### Panel Execution

1. **Seed independently.** Each seat first proposes an approach, a concrete possibility, and an uncertainty or assumption. The Hyper-Skeptic adds a rival framing with something worth building. Without separate calls, use staged disclosure and label it a single-model simulation, not independent agents.
2. **Open the creative exchange.** Inhabit each construct’s voice and method. Use direct questions and genuine uptake: “Your idea changes mine because…” Engage specific features of the material. Default to two baseline rounds; each non-skeptic materially develops a peer’s proposal. Build, invert, combine, or extend; credit the origin and show the change.
3. **Develop before pruning.** Explore different mechanisms, not variations in naming. Preserve a promising minority branch and a viable skeptic-owned rival branch, which may coincide. Retire a defeated branch explicitly, recording the decisive constraint or check. Let the skeptic learn from discussion without surrendering judgment or becoming a veto-holder.
4. **Transform when requested.** Run baseline → group-selected transformation → Hyper-Skeptic-selected transformation. Each new panel produces fresh seat proposals and at least one reciprocal round on the transformed question, reacting to prior ideas and material. Renaming seats or an unchanged solution is not transformation. Track what survived, changed, or was rejected.
5. **Reflect on a concrete trigger.** Name a contradiction, failed prediction, unsupported leap, or violated constraint and what would resolve it. Check evidence, calculations, sources, or mechanisms; revise only what is warranted. “Wait…” is welcome, not a magic word. Preserve supported work; allow no change or uncertainty. Stop when rechecking adds nothing.
6. **Check the actual proposal.** After exploration and before expanding selected concepts, inspect actual rules and constraints, not just aspirations. Check relevant facts and arithmetic using external evidence or tools when needed. Distinguish proposed, inferred, tested, and verified. Do not demand early proof of every seed or call an unbuilt concept verified.
7. **Check for collapse, then select.** Compare mechanisms, assumptions, and predictions, not wording. If alternatives collapse into one family without justification, reopen a missing axis or protected branch. Select on relevance, promise, support, and useful differences, not rhetorical confidence. Retain dissent and name the next discriminating test.

**Runtime note:** capture the actual public seeds, reciprocal changes, and requested transformations as they happen, before generating the final concept set. Respect budget and output limits; use bounded stages. Stop dependent work if a required stage is missing. Later narratives cannot prove earlier execution; “done” or “verified” is not evidence. Record public proposals and concise rationales, never private chain-of-thought.

### Panel Output

Open with this provenance header verbatim:

> *Panel voices are model-generated interpretive constructs, each "after" a named source figure's published work. No statement is a quotation of, or endorsement by, the named person.*

Then present:
- **The useful result:** the requested artifact, concepts, or recommendation; separate what is ready from what remains provisional.
- **The panel and exchange:** axes, compact seat briefs, seeds, and consequential peer/material interactions. Use tagged discussion to show friction and changes, not an exhaustive transcript.
- **Transformation lineage, if used:** operator and selector; old/new question; changed seats and grounding; preserved goal/constraints; a concrete artifact, mechanism, or prediction that differs.
- **The decision record:** what was retained or rejected and why; uncertainty, dissent, minority/rival alternatives, and next tests. Credit breakthroughs without manufacturing “aha” moments.

This is presentation order, not execution order. Capture stages first; assemble the outcome-first answer afterward. Keep paperwork proportional.

**When combining panels:** keep initial runs separate before cross-panel exposure. Distinguish within-panel siblings from independently arising cross-panel overlap. Welcome convergence: it can signal shared appeal or salience, but also common priors, prompts, or source-material attractors, not independent factual validation. Map common cores, meaningful variants, provenance, and each panel’s distinctive frontier. Unique ideas are not automatically better. Impose no novelty quotas or forced operator differences. Reopen exploration for portfolio-wide collapse, not overlap alone; repair known defects regardless of diversity.

## PANEL TRANSFORMATION OPERATIONS

Transform BOTH the seats and the working question. Re-derive source bases, personas, grounding, and approaches, then execute the new panel. Preserve the original goal and hard constraints; propose any change instead of silently making it. Change the search, not the labels. Use the six-seat roster by default. Budget by shortening rounds or running them in stages, not by erasing perspectives or changing the problem. Compress is not a v3 release operation.

### Panel Shift
Identify each panelist’s off-problem traits. Retain the chosen traits and find new experts who combine them WITH the problem in a different way. Reframe the question around that new connection.

*Intuition: move tangent to the current approach; change the angle without abandoning relevance.*

### Panel Defocus
Identify each panelist’s off-problem traits. Replace the seat with an expert focused ONLY on those traits, ignoring direct problem alignment. Broaden the working question to the context or foundations they expose; let the moderator maintain the bridge back to the original goal.

*Intuition: expand outward. Do not disguise the same domain experts as outsiders.*

### Panel Focus
Identify each panelist’s off-problem traits and retain HALF of them, choosing deliberately. Find new experts combining those retained traits WITH strong problem alignment. Narrow the working question to a consequential subproblem or bottleneck without silently shrinking the original ambition.

*Intuition: contract inward toward deeper, more specialized work.*

### Panel Rotate
Identify each panelist’s PRIMARY problem-relevant trait and SECONDARY off-problem trait. Find experts for whom Secondary becomes Primary and Primary becomes Secondary while maintaining relevance. Reframe the question so a former background condition becomes a design driver, or an optimization target becomes a constraint.

*Intuition: invert priorities, not just speaking order.*

### Panel Amplify
Identify each panelist’s most distinctive trait relative to the others. Replace the seat with the most extreme, deep version of that specialty you can ground, while maintaining problem relevance. Push the working question to that dimension’s boundary and examine what the extremity makes possible or breaks.

*Intuition: seek capability at the edge; accept that specialization may expose a blind spot.*

### Panel Reflect
Identify the core assumption or worldview underlying each seat’s expertise. Find new experts who work in the same problem domain from an OPPOSITE foundational assumption. Ask what follows if the disputed assumption is reversed, while preserving the actual goal and constraints.

*Intuition: test a viable rival worldview, not a caricature or automatic negation of facts.*

### Panel Bridge
For each seat, find a COMPLETELY DIFFERENT domain facing an analogous problem. Replace the seat with an expert whose documented work addresses that analogue. Translate the working question into the new domain’s terms, then bring back a concrete mechanism and identify where the analogy fails.

*Intuition: make a non-linear jump through structural similarity, not decorative metaphor.*

## COMMON INVOCATION PATTERN

Convene a Panel of Experts v3 for [problem], using [material]. Preserve [goal and constraints]. Use [exploration/output budget]. Design the axes before selecting the default 3 direct, 2 complementary, and 1 Hyper-Skeptic seats. Ground and embody the constructs, obtain independent starting proposals, then let them genuinely develop one another’s ideas and the material. Explore before critique, preserve minority and skeptic-rival branches, and report useful results with concise public decision records.

If transformations are requested: have the group choose and apply the first transformation, then have the Hyper-Skeptic choose and apply the second. Couple each seat transformation to a substantive question transformation while preserving the goal. The skeptic may use the group’s results but must retain its own rival judgment. Continue with the transformed panel. Select purposeful operations; do not run all seven by default or force a different operator merely for novelty.

Predecessor: [Panel of Experts v2](panel-of-experts.md). This opt-in release makes no general accuracy or creativity claim; validate the result on the work itself.
