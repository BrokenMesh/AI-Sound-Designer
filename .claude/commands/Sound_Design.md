---
description: Design sounds with variants - write sound files, check them, show them in the browser with context, read the user's choices, notes and edits, refine and export.
argument-hint: what is needed, for example "all sounds for the thief, 10 variants each"
---

# Design sounds

Task: $ARGUMENTS

Load the `sound-designer` skill first and follow it. If no task is given, ask in one sentence which sounds are needed.

1. **List the decisions.** One per action or event ("jump", "land", "laugh"). If the user named only a character or a screen, derive the events from the project and name them. Default: 10 variants per decision.
2. **Collect context.** Existing sounds, art style, a picture per decision (screenshot, render or a simple SVG) and one or two sentences on when it plays.
3. **Write the variants**, ten different ideas and not ten knob positions. Then `sounddesigner check` and `sounddesigner compare FOLDER --image ...` for every folder, look at the pictures, replace everything that is too similar or has unwanted warnings.
4. **Write `board.yaml`** and start `sounddesigner review` in the background. Tell the user in one or two sentences what to decide.
5. **When it returns**, summarise the feedback in a few lines, apply it and open the next round. Skip decisions that are finished.
6. **When everything is chosen**, ask for the target folder unless the project makes it obvious, then `sounddesigner export`.

An existing board: run `sounddesigner feedback BOARD` first and continue from there.
