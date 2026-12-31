---
name: sound-designer
description: Design, edit, analyze and compare sounds with the sounddesigner tool. Sounds are text files (YAML) with synths, building blocks, effects and external recordings; variants are shown to the user in the browser with context picture and text, and the choices, notes and edits come back as text. Use whenever a game, app or video needs sound effects, UI sounds, voices, ambience or music snippets, when an audio file should be analyzed, when a recording from the Sonniss library is needed, or when a sound should be changed.
---

# Sound Designer

You write a sound as a text file, the tool turns it into audio. You cannot hear, so you check with numbers and pictures. The user decides by ear in the browser.

```
sounddesigner --help
```

If the command is missing: `uv tool install --editable "$HOME/Documents/Projects/Code/Python/AI-Sound-Designer"`, on another computer `uv tool install git+https://github.com/BrokenMesh/AI-Sound-Designer`.

## Workflow

1. **Understand the place.** Who makes the sound, how often does it play, how long may it be, realistic or cartoon? Look into the project for existing sounds, pictures and the art style. Ask only if the direction is really open.
2. **Look for material.** `sounddesigner list presets`, `list synths`, `list effects`, `describe NAME`, `library search WORDS`.
3. **Write the variants**, one file each, named `01-short-word.sound.yaml`.
4. **Check** with `check`, then `compare FOLDER --image sheet.png`, and open the picture with Read. Fix every warning you did not intend.
5. **Write the board** and start `review` in the background. It opens the browser and ends when the user presses *Send to AI*. The feedback is printed at the end.
6. **Work in the feedback**, then open the same board again. Repeat until everything is chosen.
7. **Export** with `sounddesigner export board.yaml --to FOLDER`.

## Sound file

```yaml
name: Wooden chest opens
description: Heavy lid, then the hinge           # shown to the user below the name
knobs:                                           # optional main controls, first in the editor
  size: {value: 0.5, low: 0, high: 1, text: jewel box to treasure chest}
layers:
- name: hinge
  source: {type: preset, name: door_creak, knobs: {pitch: 700, time: 0.6}}
  gain: -4                                       # dB
- name: lid
  start: 0.55                                    # seconds
  source: {type: modal, material: wood, freq: =260-150*size, hardness: 0.5}
  effects:
  - {type: eq, freq: 250, gain: 4}
- name: sparkle
  start: 0.6
  source: {type: osc, wave: triangle, freq: {from: C5, to: C6, time: 0.3}}
  env: {attack: 0.01, decay: 0.5}
  repeat: {pitches: [0, 4, 7], interval: 0.07, gain_step: -2}
  gain: -16
effects:                                         # on everything
- {type: reverb, space: room, mix: 0.12}
```

- Every source is brought to full level first. `gain` sets the balance: 0 is the main layer, -6 clearly present, -12 supporting, -20 a hint.
- `describe layer env repeat sound` lists the remaining settings (`pan`, `pitch`, `length`, `duration`, `loop`, `seed`, `normalize`).
- Values marked `~` in `describe` can move: `{from: 300, to: 900, time: 0.2, curve: fast}`, `{points: [[0, 300], [0.1, 900]]}`, `{value: 300, lfo: {rate: 6, depth: 1}}`, `{value: 300, wobble: {rate: 4, depth: 2}}`. On Hz values the depth is in semitones. Any number can be `{random: [low, high]}`.
- `=...` calculates with knobs: `=80+40*size`, `"=lerp(200, 90, size)"`, `"=glide(2000, 100, size)"`. Put it in quotes when it contains a comma.
- `env` without `sustain` is a hit. With `sustain` it needs a `length`.
- `repeat` works with every source: steps, laughs, melodies (`pitches`), bouncing (`speedup: 0.75`).
- `{type: group, layers: [...]}` bundles layers. `describe NAME --full` prints a preset as an example to copy from.
- For ambience set `duration: 8` and `loop: 1`, the result repeats without a gap.

**Voices.** `say` is spelled by ear: `ha ha`, `hup`, `uff`, `oi`, `mua ha ha`. Pitch: man 110, woman 210, child 320. `size` changes the head: 0.7 giant, 1.4 child, 1.8 mouse. Raise pitch and size together for small characters. The voice is a cartoon voice, for a realistic human use a recording.

**External sounds.** `{type: sample, file: "lib:..."}` or a path next to the sound file. `library search door metal --max 3` finds recordings, `analyze "lib:..."` shows how many takes are inside, `take: 3` plays only the third. Layering a recording with a synth layer often sounds best. `library add FOLDER` adds folders, zip files are read without unpacking.

## Good variants

- Ten variants are ten **ideas**, not ten knob positions: another material, voice or no voice, realistic, cartoon, retro, minimal, one surprising. Say in `description` what makes each one different.
- `compare` prints the most similar pairs. Below 5 people hear nearly the same sound: change or replace one.
- After the direction is clear, go the other way: stay close to the favourite and vary one thing at a time. `vary FILE --count 6 --amount 0.15` makes small random changes.
- Sounds that play often must be short, start at once (attack below 10 ms), stay below about 0.4 s and must not have a loud range between 2 and 6 kHz.
- Start with one to three layers. Add a layer only if it does something: weight (`drop`), contact (`modal`, noise), movement (`rustle`, `whoosh`), space (`reverb`).
- Reverb only when the game does not add its own.

## Check without ears

`analyze FILE --image picture.png` prints length, loudness, envelope, tone, pitch and warnings.

- *in words* must fit the idea. A heavy landing that is "bright" is wrong.
- In the picture horizontal lines are tones, vertical lines are hits, clouds are noise, green dots are the pitch.
- To imitate a recording: analyze it, use *as points* for `freq: {points: ...}` and *as modes* for `modal: {modes: ...}`, then compare both.
- Tell the user honestly that you checked numbers, not the sound itself.

## Board

```yaml
title: Thief, character sounds
message: First round, from realistic to cartoon   # what the user should know now
decisions:
- id: thief_jump                                  # becomes the file name at export
  title: Jump
  group: Movement                                 # heading in the list
  image: images/jump.png                          # screenshot or drawing of the situation
  context: Plays hundreds of times, must start at once.
  message: Number 3 and 7 are new, both based on your favourite
  pick: 1                                         # how many may be chosen
  variants: jump/*.sound.yaml                     # or a list of files
```

- One board holds many decisions. For all sounds of a character make one decision per action with its own folder.
- Always give context: a picture (screenshot of the game, render, simple SVG) and one or two sentences about when the sound plays. Write texts in the user's language.
- Put the board into the project it belongs to, for example `sound_design/thief/board.yaml`.
- Start `sounddesigner review board.yaml` with `run_in_background: true` and end your turn with one sentence on what to decide. You are woken up when the user sends. Never press the button for the user.
- `sounddesigner feedback board.yaml` prints the current state at any time. Notes are saved while the user types.

## Read the feedback

- Numbers in notes ("like number 5") mean the line *numbers on screen*.
- *edited by the user* lists every changed value. That is the clearest hint on taste: apply the same direction to the other variants.
- *WANTS NEW VARIANTS*: read the notes, keep liked files, add new files with the next numbers and `based_on: 05-name.sound.yaml`. They are marked *New* in the browser. Remove old variants from the board only when the user is done with them.
- Never overwrite files ending in `-edit1.sound.yaml`, they belong to the user.
- Something chosen and no open wishes: this decision is finished.

## Export

`export board.yaml --to FOLDER --format ogg` writes one file per decision. `--takes 4` writes four slightly different versions, good for steps and hits. Godot: wav for short sounds, ogg for long loops.

## Licence of the Sonniss recordings

Use in games is free, also commercially and without credit. Passing the recordings on as sounds is forbidden, also changed ones. So never commit audio files with library material to a public repository. The text files only contain the name and are fine.
