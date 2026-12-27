# Racing online

A track takes up to 24 cars, on an online server or against the computer. Every track's folder has an `ONLINE.txt` with its own number for each layout, the lines a server's settings need, and the files to copy.

## How many cars

An online server lets in no more cars than the layout has pit boxes ([a server host's guide](https://help.freakhosting.com/games/assetto-corsa/setting-up-a-custom-track-in-assetto-corsa)). Content Manager shows that number beside the track.

| Road | Two lanes (6 m wide or more at the start) | One lane |
|---|---|---|
| Under 500 m | 8 | 5 |
| 550 m | 16 | 8 |
| 1,000 m | 22 | 11 |
| 1,130 m | 24 | 12 |
| 2,000 m | 24 | 17 |
| 3,050 m and longer | 24 | 24 |

- **It can be fewer.** The cars stand behind the start line, so a street corner or a hairpin close behind it, or a pole right beside a car's place, leaves places out.
- **A circuit on public roads** takes 24 where the ground beside the road has that many level places for pit boxes, and fewer where it hasn't.
- **A race track** takes as many as its painted grid and pit lane hold, up to 26.

`docs/ac-format.md` ("Grid", "Pits" and "Closed circuits") says how the places are chosen.

## Setting up a server

**Everyone needs the same copy of the track,** the server included. Send the same zip to everybody: a track built again later can have a slightly different road, because the map data under it changes. A server doesn't always notice. It always compares the layout's `surfaces.ini`, but the track's model only if it's told to ([a track modder's answer](https://www.overtake.gg/threads/what-breaks-the-checksum-of-a-track-for-online-compatibility.202842/)), and then players can see each other's cars float or sink.

**With Content Manager** ([a host's steps](https://help.freakhosting.com/games/assetto-corsa/using-ac-server-wrapper-content-manager)):

1. Open the Server tab. If it isn't there, turn it on in Content Manager's settings.
2. Make a preset: choose the track and the layout, set the capacity to the layout's number or less, and add that many cars to the entry list.
3. Save it. Run it on your own PC, or press Pack for a rented server: choose the server's system (often Linux), and leave out the server program if the host already has it. The pack has the settings and the few files of the track and cars that the server needs.

**By hand,** in the server's own files:

- `cfg/server_cfg.ini`: `TRACK` is the track's folder, `CONFIG_TRACK` the layout's folder (`forward`, `reverse` and so on, or nothing on a track with one layout), and `MAX_CLIENTS` the number of cars.
- `cfg/entry_list.ini`: one block for each car, from `[CAR_0]` on. The server stops reading [at the first number missing](https://www.gamehostbros.com/guides/games/assetto-corsa/max-players), and holds as many players as the smaller of the list and `MAX_CLIENTS`.
- `content/tracks/<track>/`: the layout's `data/surfaces.ini` and its `models_<layout>.ini`, in the same folders as in the game. On Linux, capital letters in the names count.

## What to expect

- **Practice on a road with two ends:** every player starts from a place of their own on the road behind the start line. The cars stand far enough apart that one at the back can drive out down the middle, or past the others on the right on a narrow road. A lap is one run from start to finish; go back to the pits from the game's menu for another.
- **A circuit or a race track:** practice starts beside the road or in the pits, and the race from the grid.
- **Not tried yet:** a race (rather than practice or qualifying) online on a road with two ends. The game counts a race in laps or minutes, and such a road has only the one run.
