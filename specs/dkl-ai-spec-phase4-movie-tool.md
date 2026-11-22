# DKL AI Project: Phase 4 Specification, Multi-Agent Movie Tool

| Item | Value |
|---|---|
| Project | AI agent for Donkey Kong Land (Game Boy, 1995) |
| Phase | 4: Show many runs at the same time on the full level |
| Writing standard | ASD-STE100 (Simplified Technical English) |
| Prerequisites | Phase 2 (background files), Phase 3 (replay frames, sprite cache, episode results) |
| Status | Implemented with Phase 3. Results: `specs/phase3-4-report.md`. |

## 1. Purpose

This specification defines a tool that shows many runs at the same time on the level background.
The tool has two parts:

- A renderer that writes an MP4 file.
- A browser viewer. The user can play, stop, filter and color the runs.

The two parts use the same configuration format and the same data.
The user can set up a movie in the viewer and then render it as an MP4 file.

## 2. Scope

Phase 4 includes:

- The data export for the viewer.
- Run selection and time alignment.
- Sprite coloring by attribute.
- Camera modes: full map, zoom and follow.
- Overlays: legend, labels, trails and death markers.
- The MP4 renderer and the browser viewer.

Phase 4 does not include changes to the training or to the replay data.
The tool must work with the data from Phase 3 without an emulator.

## 3. Definitions

| Term | Definition |
|---|---|
| Movie | The output: an MP4 file or a session in the viewer |
| Selection | The set of runs in a movie |
| Movie time | The time in the movie. Movie frame 0 is the start of the runs. |
| Ghost | One run in the movie. The tool draws the ghost as a colored sprite. |
| Color attribute | The value that sets the color of a ghost (for example: generation, fitness, stop condition) |
| Viewport | The part of the level that the movie shows |
| Zoom | The number of output pixels for each level pixel |
| Native view | A viewport of 160 x 144 level pixels. This is the size of the Game Boy screen. |
| Target | The run that the camera follows |
| Leader | The ghost that is alive and has the highest X at the current movie frame |

## 4. Input data

| Data | Source |
|---|---|
| Background | `backgrounds/map_XX/indices.png` and `meta.json` (Phase 2) |
| Sprite cache | `sprites/atlas.png` and `index.json` (Phase 3) |
| Episode results | `runs/<experiment_id>/episodes.parquet` |
| Replay frames | `runs/<experiment_id>/replays/*.parquet` |

## 5. Run selection

The configuration selects the runs with filters. All filters are optional.

| Filter | Example |
|---|---|
| Experiment | `ga_jj_001` |
| Generation range | 0 to 200 |
| Each K-th generation | K = 10 |
| Checkpoint range (PPO) | 0 to 5 000 000 |
| Stop condition | S05 only |
| Best K of each generation | K = 10 |
| Episode IDs | A list of IDs |
| Random sample | 200 runs, seed 1 |

Rule: The tool must show a warning if the selection contains more than 1000 runs.

## 6. Movie types

| ID | Type | Description |
|---|---|---|
| MT1 | Simultaneous | All selected runs start at movie frame 0. Example: all 100 individuals of one generation. |
| MT2 | Progression | The tool shows the generations one after the other. Each generation starts at movie frame 0 of its part. The configuration sets the time for each generation. |
| MT3 | Best of each | The best run of each selected generation. All start at movie frame 0. |

Time alignment: all runs in Phase 3 start from the same save state. Movie frame F shows each run at its emulator frame F.
For PPO runs, subtract the start delay. Then all runs start to move at the same movie frame.

## 7. Sprite coloring

### 7.1 Color method

The sprite cache stores color indices (0 to 3). The tool converts them to colors at render time.

1. Index 0 is transparent.
2. Calculate the base color of the ghost from the color attribute (Section 7.2).
3. Index 3 (darkest) = base color at 50% brightness. Index 2 = base color. Index 1 = base color at 150% brightness, limited to white.
4. Draw an outline of 1 output pixel around the sprite. Use black or white. Select the color with the higher contrast to the background below the sprite.
5. Apply the ghost opacity. Default opacity = 0.7.

### 7.2 Color attributes

| Attribute | Type | Default color map |
|---|---|---|
| Generation or checkpoint | Continuous | Viridis |
| Fitness | Continuous | Plasma |
| Max X | Continuous | Plasma |
| Rank in generation | Continuous | Viridis, reversed |
| Stop condition | Category | Fixed colors: S05 green, hit red, bonus blue, timeout gray |
| Algorithm (GA or PPO) | Category | Two fixed colors |
| Single color | None | One color for all ghosts |

The configuration can set a different color map and a value range.
For a continuous attribute, the tool calculates the range from the selection if the configuration does not set it.

### 7.3 Background

To make the ghosts easy to see:

| Option | Default |
|---|---|
| Background brightness | 60% |
| Background saturation | 0% (the Game Boy palette is gray) |
| Background palette | DMG gray. Option: DMG green. |

## 8. Camera

### 8.1 Camera modes

| ID | Mode | Description |
|---|---|---|
| CM1 | Full map | The viewport contains the full level. The zoom fits the level width to the output width. |
| CM2 | Fixed | The configuration sets the viewport center and the zoom |
| CM3 | Follow target | The viewport center follows one run. The configuration gives the episode ID. |
| CM4 | Follow leader | The viewport center follows the leader |
| CM5 | Follow group | The viewport contains all living ghosts. The zoom changes when the group becomes larger or smaller. |

### 8.2 Zoom

| Rule | Requirement |
|---|---|
| Z01 | The minimum zoom shows the full level (CM1). |
| Z02 | The maximum zoom shows the native view (160 x 144 level pixels). |
| Z03 | The user can set any zoom between the minimum and the maximum. |
| Z04 | Use nearest-neighbor scaling for zoom values of 1 or more. Do not blur the pixels. |
| Z05 | For zoom values below 1, make a downscaled background for each zoom level ahead of time. Draw the sprites at a minimum size of 4 x 4 output pixels, or as a colored dot. |

Note: Jungle Jaunt is much wider than it is high. At full map zoom, the level is a thin strip. The viewport can then be larger than the level; the renderer shows only the level part and fills the rest with a dark color.
Option for CM1: split the level into 2 to 4 rows (wrap). The tool draws each ghost in the row that contains its X.

### 8.3 Camera movement

| Rule | Requirement |
|---|---|
| CA01 | In follow modes, move the camera smoothly. Use a damped spring or an exponential filter. Default time constant = 0.3 s. |
| CA02 | Keep the viewport inside the level. Do not show areas outside the map. |
| CA03 | When the target dies, keep the camera at the death position for 1 second. Then change to the leader or stop. The configuration selects the behavior. |
| CA04 | A camera path can have keyframes. Each keyframe has a movie time, a camera mode, a zoom and an optional target. The tool changes between keyframes smoothly. Default change time = 1 second. |

Example camera path: start in CM1 for 3 seconds, zoom to the native view on the best run, follow it to the end of the level, zoom out to CM1.

### 8.4 Target highlight

When the camera follows a target:

1. Draw the target at 100% opacity, on top of all other ghosts.
2. Use the original game colors for the target, or a highlight color. The configuration selects the option.
3. Reduce the opacity of the other ghosts. Default = 0.4.

## 9. Overlays

| Overlay | Description | Default |
|---|---|---|
| Legend | Color bar for continuous attributes, list for categories | On |
| Label | Experiment, generation or checkpoint, run count | On |
| Clock | Movie time and game time (frames / 60) | On |
| Alive counter | Number of ghosts that are alive | On |
| Trail | Line of the last T seconds of positions for each ghost | Off. T = 1 s. |
| Death marker | A cross at the stop position. It stays for D seconds and then fades out. | On. D = 2 s. |
| Finish marker | A flag at the stop position of S05 runs | On |
| Target info | Episode ID, fitness, stop condition of the target | On in CM3 |
| Heat map | Density of all positions of the selection, drawn below the ghosts | Off |

## 10. Frame rate

| Item | Value |
|---|---|
| Replay frame rate | 15 per second (each 4th emulator frame, Phase 3) |
| Output frame rate | 30 per second. Configurable. |
| Interpolation | Linear for the position. The sprite image changes at each replay frame. |
| Playback speed | 1x = game speed. Configurable from 0.25x to 8x. |

A ghost stops at its last replay frame. After its death marker fades out, the tool does not draw the ghost.

## 11. Configuration

One file (YAML or JSON) describes a movie. The renderer and the viewer use the same format.

| Section | Contents |
|---|---|
| `data` | Paths to the background, the sprite cache and the run folders |
| `selection` | Filters (Section 5) |
| `movie` | Movie type (Section 6), time for each generation (MT2) |
| `color` | Attribute, color map, range, opacity, background options |
| `camera` | Mode, zoom, target, keyframes |
| `overlays` | On or off and the parameters of each overlay |
| `output` | Width, height, frame rate, speed, file name |

The viewer has an "Export configuration" button. The renderer reads the exported file.

## 12. Data export for the viewer

The viewer runs in a browser without a server-side program. It reads a static folder.

| File | Contents |
|---|---|
| `background.png` | Background with the palette applied |
| `background_zXX.png` | Downscaled backgrounds (rule Z05) |
| `sprites.png`, `sprites.json` | Sprite atlas and index |
| `episodes.json` | One entry for each selected run: ID, generation, checkpoint, fitness, max X, stop condition, frame count |
| `frames.bin` | Replay frames as packed binary arrays (x, y as Int16; sprite index as Uint16). One block for each run. |
| `frames.json` | Offset and length of each run in `frames.bin` |

Rule: The export for 500 runs of 1500 replay frames must be less than 50 MB.

## 13. MP4 renderer

| Item | Requirement |
|---|---|
| Language | Python (NumPy, Pillow) |
| Encoder | ffmpeg, H.264. Default preset: veryfast. Option: slow, for the final quality. |
| Default output | 1920 x 1080, 30 frames per second |
| Command | `render_movie.py config.yaml` |
| Speed target | 500 ghosts at 1920 x 1080: 10 output frames per second or faster |
| Progress | Show the frame count and the estimated time |

## 14. Browser viewer

| Item | Requirement |
|---|---|
| Technology | One HTML file, JavaScript, Canvas 2D or WebGL |
| Controls | Play, stop, step forward and back, timeline slider, speed |
| Selection | Filters from Section 5 that work on the exported data |
| Color | Attribute and color map selection. The change shows immediately. |
| Camera | Mode selection. Zoom with the mouse wheel. Move with drag. |
| Follow | Click a ghost to follow it (CM3). Press Escape to stop. |
| Information | Move the mouse on a ghost to see its episode ID, generation and fitness |
| Keyframes | Add a camera keyframe at the current movie time |
| Export | Export the configuration for the renderer |
| Performance | 500 ghosts at 60 frames per second on a laptop browser |

## 15. Tests

| ID | Test | Pass criterion |
|---|---|---|
| T01 | Position accuracy | Render one run at the native view without color. Compare 20 frames with the emulator screen. The Kong is at the same position. |
| T02 | Color map | Render 3 ghosts with known attribute values. The base colors are equal to the color map values. |
| T03 | Outline contrast | Render a ghost on a dark tile and on a light tile. The outline color changes. |
| T04 | Full map | Render CM1. All ghosts are inside the level image. |
| T05 | Zoom range | Change the zoom from the minimum to the maximum. The viewport size at the maximum is 160 x 144 level pixels. |
| T06 | Follow target | Follow a run in CM3 at the maximum zoom. The target is always in the viewport. |
| T07 | Viewport limits | Follow a run near the level start and the level end. The viewport stays inside the map. |
| T08 | Keyframes | Render the example camera path (Section 8.3). The changes are smooth. There are no jumps. |
| T09 | Same result | Export a configuration from the viewer. Render it. The first frame is equal to the viewer frame at the same size. |
| T10 | Death marker | A run stops with S01. The cross shows at the stop position and fades out after 2 seconds. |
| T11 | Performance | Measure the renderer speed and the viewer frame rate with 500 ghosts |
| T12 | Export size | Export 500 runs. The size is less than 50 MB. |

## 16. Deliverables

| ID | Deliverable | Format |
|---|---|---|
| D01 | Data export script | `export_viewer_data.py` |
| D02 | MP4 renderer | `render_movie.py` |
| D03 | Browser viewer | `viewer/index.html` |
| D04 | Configuration schema with comments | `movie.example.yaml` |
| D05 | Three example movies: MT1 for the first generation that completes the level, MT2 for generations 0 to the end, MT3 with a follow camera on the best run | MP4 |
| D06 | Test suite T01 to T12 | pytest, plus a manual checklist for the viewer |

## 17. Completion criteria

Phase 4 is complete when all of these conditions are true:

1. Tests T01 to T12 pass.
2. The three example movies (D05) exist and are correct.
3. A movie made in the viewer and rendered as MP4 looks the same in both tools.

## 18. Open items

| ID | Item | Action |
|---|---|---|
| O01 | Is the wrap option in CM1 easy to read? | Make a test movie. Decide if wrap is the default. |
| O02 | Do PPO runs and GA runs in one movie need a different sprite shape? | Decide after the first mixed movie |
| O03 | Is the Game Boy palette of the original sprites good for the target highlight? | Compare with a highlight color |
