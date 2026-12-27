# Two-way traffic (a trial)

Other cars on the road, keeping left in both directions, while the player drives. This is a trial (December 2026), to see whether it's worth building properly. No build makes it: a script adds it to a track that is already built, in a layout of its own.

**Status:** made, with cars and a small game mode of our own, and driven in the game: it works (see "In the game"). Nobody has judged yet whether it's fun.

## Try it

```sh
mapcreator build job.json              # with "layouts": "both", the default
python scripts/add_traffic.py job.json
```

The second command takes a few seconds, and writes to `05b_traffic` in the job's work folder:

- a copy of the track, and its zip, with one more layout, `traffic`, made from the forward one. Install it as any other track.
- `traffic_mode_and_cars.zip`, 1 MB, to unpack by hand in Assetto Corsa's own folder:
  - 28 cars for the traffic. CSP comes without cars for its traffic, and downloads its own the first time unless it finds some there.
  - our game mode, **Country traffic**, which shares CSP's traffic out for a road with a lane each way.

  To take it out again, delete the folder `extension/lua/new-modes/mapcreator-country-traffic`, and the files starting with `mapcreator` in `extension/lua/tools/csp-traffic-tool/data`.

Then in Content Manager, pick the **Country traffic** mode, the track and its layout "... with traffic". Two settings, there and, with a recent CSP, in the Esc menu while driving (build 3465 doesn't let a mode add any):

- **Oncoming cars a minute**, 0 to 40. It starts at 10.
- **Cars ahead, going your way**, 0 to 10. It starts at 3. With 0, nobody holds you up.

After reinstalling a rebuilt track, delete `cache/traffic/<track>_traffic.bin` in the game's folder: CSP keeps its own copy of the lanes there, and uses it unless the track's file is newer.

## Offline or online

There are two ways to have traffic, and they share nothing but where the lanes run.

| | Offline: CSP's traffic | Online: AssettoServer |
|---|---|---|
| Who runs the cars | The player's own game | A server |
| What the player needs | CSP, with its traffic in it, and our mode and cars | CSP 0.1.77 or newer by default, and the car models the server uses |
| What someone else needs | Nothing | To run the server, with a slot for every traffic car |
| What the track needs | A layout with `data/traffic.json`, the tag, and extended physics allowed | Nothing. The server reads `ai/fast_lane.aip` from its own copy |
| How cars look | Our four shapes in seven colours, plain, with wheels that turn and lights that work; or CSP's two models | Any car of the game's |
| Replays | The traffic isn't in them | It is, as it's made of ordinary cars |

**The trial is the offline one.** Our players build a road and drive it by themselves, and need nothing but CSP, which our tracks need anyway. The online file costs nothing more, as it's the same lanes, so the script writes it too: `traffic/ai/fast_lane.aip`. A server owner copies it to the `ai` folder of the layout their server runs, an ordinary one, and sets `EnableAi` and, in `AiParams`, `TwoWayTraffic: true`. It hasn't been run on a server.

Read from the published sources of both on 27 December 2026: CSP's traffic tool and mode ([acc-lua-internal](https://github.com/ac-custom-shaders-patch/acc-lua-internal), commit `2031bd2`) and [AssettoServer](https://github.com/compujuckel/AssettoServer) (commit `28ee0bb`). Which CSP release first had the mode isn't written there.

## Why a mode of our own

CSP has a Traffic mode, which lists our layout too. It's made for city motorways, and on a country road:

- **Nine in ten cars end up in the player's queue.** Each starts in either direction at random, somewhere 400 to 1,000 m from the player. Oncoming cars are soon met and gone, while those going the player's way stay near.
- **Oncoming drivers brake to pass.** CSP's drivers brake for any car that comes within about 15 m, even on its own side of the road. In the runs below, two in three lost more than 30% of their speed as they met the player, and most waited for good where the player stood still in their own lane.
- **It has too many cars.** It can't be set under 100 in Content Manager. The Esc menu has a slider for it, but in the published source the slider calls something that isn't there (`traffic.restart`).

The track's lane file can't mend that. A faster lane for the player's direction gave 3 oncoming cars a minute at best, against 2. Leaving that lane out gave 19, with nobody at all going the player's way.

So ours (`core/traffic_mode.py`, a short Lua script) runs CSP's traffic through the library CSP offers to new modes, and changes two things: who starts where, and that an oncoming driver keeps going where their lane is clear. Where a CSP's traffic code differs from the published one, it says so in CSP's log and runs that traffic as it is, with 30 cars.

CSP's author asks people who make a new mode with traffic to maybe get in touch first, so that later CSP versions don't break it. Nobody has yet. That's for before anything is released.

## Why a layout of its own

CSP lets a mode move cars only where the layout's `surfaces.ini` allows it: `WAV_PITCH=extended-0` for the first surface, and `ALLOW_NEW_MODE_SCRIPTS=1`. The first crashes the game without CSP, and an online server compares the file with its own. So the ordinary layouts keep theirs. In the copy, every file of the ordinary track is the same to the byte (`tests/test_traffic.py`).

The layout doesn't allow tools or track scripts to use physics (`ALLOW_TOOLS`, `ALLOW_TRACK_SCRIPTS`), which neither mode needs.

## Choices

- **Where cars drive.** Half way between the middle of the road and its left edge, at most 1.8 m from the middle, so wide shoulders and parking are left alone. With three marked lanes or more, in the leftmost going their way. The lanes come from the road's own middle line, widths and marked lanes, as built.
- **One-way roads and roundabouts** carry the player's direction only. The oncoming lane stops there and starts again after, so oncoming cars vanish at a roundabout.
- **Too narrow.** A road is refused where more than 5% of it is under 5 m wide, since two cars can't pass.
- **Speeds.** From 0.7 to 1.15 of the road's limit, by driver (80 km/h where the limit isn't known, 60 km/h on gravel), and slower in bends, for a fastest driver at 0.37 g and an average one at about 0.24 g. All of these are estimates. CSP spreads the drivers evenly over that range. Our mode takes those going the player's way from the faster half.
- **No overtaking or turning round.** Allowed by default, it sends a held-up car into the oncoming lane.
- **The player starts in the left lane**, not in the middle of the road as in the other layouts, or the first oncoming car would hit them.
- **Side roads have no traffic**, and no car turns off.
- **The cars** are the parked cars' shapes (`core/parked_cars.py`): a sedan, a hatch, an SUV and a dual-cab ute, with no badge, name or plate, as common as each is on the road. They have no drivers, indicators or sound.

## What was checked, and what wasn't

CSP's own traffic code was run outside the game on a trial track, 12.8 km of Grasstree Hill Road (6.4 m wide), with stand-ins for the game, and with what CSP is told of our cars. The player in it drives at about the limit and stays behind the car ahead, without overtaking. Six runs of up to twelve minutes for each line, over the same stretch:

| Mode | Set to | Oncoming cars met | The player's average speed |
|---|---|---|---|
| Ours | 5 a minute, 3 ahead | 5 a minute | 67 km/h |
| Ours | **10 a minute, 3 ahead** | 10 a minute | 67 km/h |
| Ours | 20 a minute, 3 ahead | 19 a minute | 67 km/h |
| Ours | 10 a minute, none ahead | 10 a minute | 75 km/h |
| CSP's | 30 cars (it can't be set so low) | 2 a minute | 40 km/h |
| CSP's | 100 cars, its least | 9 a minute | 31 km/h |

- In our mode, 1 in 70 oncoming cars lost more than 30% of its speed as it met the player. In CSP's, 2 in 3 did.
- The numbers hold for a player who drives the road the other way, and for one who drives 40% faster and overtakes.
- Every car went the right way, and kept to its lane: at the worst moment of all the runs, a car's corner was 7 cm over the middle of the road, and 8 cm over the edge.
- Every point of both lanes lies on the road, within 2 cm of its surface.

### In the game

Driven on the trial track on 27 December 2026, on CSP build 3465, by a test driver that keeps to its lane but doesn't brake for the car ahead. Two drives of five minutes, at 10 oncoming cars a minute and 3 ahead:

- The mode loads, asks for no download, and Content Manager shows its two settings before the drive.
- 8 and 9 oncoming cars a minute went by, most of them at 45 to 88 km/h, 3.3 to 6 m from the player's car, middle to middle. Three cars were always ahead.
- The cars stand on the road, with their wheels and lights, and no holes. They look simple, and their windows are a plain teal.
- Two oncoming cars in each drive stopped in the road. Just before, the test driver, which doesn't brake for other cars, had run into the car ahead. The first most likely stopped for that car, and the second queued behind it.
- **Up to 25 oncoming cars were on the road at once** late in a drive, from 3 at its start. Outside the game it peaks at 19 to 26 on the winding part of the road, where they are slow, and falls back to about 10 after it.
- After a gentle touch, nose to nose at 12 km/h, the other car stood askew on the verge and up to four queued behind it, one or two of them overlapping. Nothing was thrown about.

Not known yet: the frame rate with several cars in view, drives longer than five minutes, other CSP releases, and whether it's fun.

## Known limits

- **The last kilometre has fewer oncoming cars**, since none start beyond the road's end.
- **The mode and the cars are unpacked by hand**, once.
- **A car that has been hit stays where it is** until the player is two kilometres away, and those behind it wait, even where it stands clear of their lane.
- **What is set in the Esc menu lasts for the session.** Content Manager keeps what is set there.

## Building it properly

If the trial is worth it, the next step would be a tick box on the build page, and the lanes written by the track stage. The mode and the cars would then be a download of their own on the website, or go in every track's zip, and CSP's author would be told first.
