# AI-Sound-Designer

Design sounds as text files. An AI writes variants, you listen to them in the browser next to a picture and a description, choose, edit or leave a note, and the AI continues from there.

```
text file  ->  sounddesigner  ->  audio
AI writes 10 variants  ->  browser  ->  your choice, notes and edits  ->  AI refines  ->  export
```

## Setup

```powershell
uv tool install --editable .
```

This adds the command `sounddesigner`. Add your sound libraries once, zip files are read without unpacking:

```powershell
sounddesigner library add "L:\Media\Sonniss.com-GDC2026-GameAudioBundle"
```

## Try it

```powershell
sounddesigner review examples/thief/board.yaml
```

Four decisions with ten variants each. *Send to AI* saves everything and prints the feedback.

## Use with Claude Code

`.claude/` contains the skill `sound-designer` and the command `/Sound_Design`. Copy both into `~/.claude` to use them in every project:

```powershell
Copy-Item .claude\skills\sound-designer $HOME\.claude\skills -Recurse -Force; Copy-Item .claude\commands\Sound_Design.md $HOME\.claude\commands
```

Then for example: `/Sound_Design all sounds for the thief, 10 variants each`.

## A sound

```yaml
name: Landing with loot
layers:
- name: body
  source: {type: preset, name: land, knobs: {weight: 0.6}}
- name: coins
  start: 0.03
  source: {type: particles, material: coins, density: {from: 200, to: 10}}
  env: {attack: 0.003, decay: 0.5}
  gain: -10
- name: recording
  source: {type: sample, file: "lib:Some Library/cloth jump 01.wav", take: 2}
  gain: -6
effects:
- {type: reverb, space: street, mix: 0.1}
```

| Part | What there is |
|---|---|
| Synths | oscillator, additive, FM, morph, chip, plucked string, noise, kick, drum, cymbal, struck materials, particles, friction, rustle, whoosh, wind, water, crackle, birds, engine, voice |
| External | recordings from files or libraries with take selection, granular |
| Building blocks | 87 ready sounds with simple knobs: footsteps, character, impacts, objects, nature, UI, weapons, magic, machines, music |
| Effects | filters, equalizer, distortion, dynamics, rooms, echo, distance, walls, small speakers, chorus, doppler, pitch, stretch, reverse and more |

Most values can move over time, every sound can have its own knobs, and the same file always gives the same result.

## Commands

| Command | Purpose |
|---|---|
| `list`, `describe NAME` | all synths, effects and building blocks with their settings |
| `check FILES` | find mistakes, with suggestions |
| `render FILES -o FOLDER` | write audio files |
| `analyze FILES --image P.png` | length, loudness, envelope, tone, pitch, resonances, warnings, spectrogram |
| `compare FILES --image P.png` | table of several sounds and the most similar pairs |
| `vary FILE --count 6 --amount 0.2` | random variants |
| `library add / search / info` | external sounds |
| `review BOARD` | open the browser and wait for the decisions |
| `feedback BOARD` | print choices, notes and edits |
| `export BOARD --to FOLDER --takes 3` | write the chosen sounds, several takes against repetition |

## In the browser

- Click a waveform to play from there, or press 1 to 9. The waveforms share one time scale, the color shows dark (blue) to bright (orange).
- *Same loudness* makes the comparison fair, louder sounds always seem better.
- *Edit* opens all layers, effects and settings. You can add effects, building blocks and recordings, or edit the text. *Save as variant* never changes the original.
- Notes are saved while you type, next to the board as `board.feedback.json`.

## Licence of external sounds

Recordings from the Sonniss bundles may be used in games but not passed on as sounds. Audio files are therefore ignored by git, sound files only contain the name of a recording.

## Development

```powershell
uv sync
uv run pytest
```

```
sounddesigner/
  core/       parameters and automation, registry, file format, rendering, signal processing
  synths/     sound generators, one function each
  effects/    effects, one function each
  presets/    building blocks as YAML
  review/     board, feedback, local server, browser page
  analysis.py picture.py library.py variation.py cli.py
```

A new synth or effect is one decorated function. Checks, `describe` and the controls in the browser come from its parameter list.

Settings and cache are in `~/.sounddesigner`.
