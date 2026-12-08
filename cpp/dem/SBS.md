# dem: build on Linux and macOS, and side-by-side (SBS) stereo for XR glasses

## Build and run

    make
    ./dem [input raster file]        # e.g. python3 run.py

`make` works on Linux (needs freeglut and GLEW: `sudo apt install freeglut3-dev libglew-dev`)
and on macOS, Apple Silicon or Intel (needs only the Xcode Command Line Tools:
`xcode-select --install`; no GLEW, because the VBO functions are part of macOS's OpenGL).

Changes made for this (behaviour otherwise unchanged):
- `Makefile`: recipe lines now start with a tab (with spaces, `make` stops with
  "missing separator"); GLEW linked on Linux only; macOS flags without `-march=native`
  (not accepted by every Apple clang on Apple Silicon) and without compiling `misc.h` as a
  precompiled header. The macOS link line has `-v` (verbose) for now. New `make clean`
  target. Linux flags are unchanged.
- `misc.h`: `#define str string` moved below the standard `#include`s. Above them it renamed
  libc++'s `std::basic_stringbuf::str()` to `string()`, so macOS couldn't link `misc.o`
  (Linux's libstdc++ hid the problem).
- `dem.cpp`: GLEW is included and initialized on Linux only; on macOS VBOs are used directly.

## Side-by-side stereo (macOS, VITURE Luma Pro XR glasses)

With no glasses in 3D mode connected, dem behaves exactly as before.

**Setup:** glasses connected as an *extended* display; VITURE's Immersive 3D (2D-to-3D
conversion) turned off. Start dem, then press and hold the right-arm button (R1) on the
glasses for ~3 s to switch them to 3D (SBS) mode.

**Automatic:** dem checks for the glasses at startup and every 2 s. When they're in 3D mode,
the window moves onto them, goes full-screen, and draws a left-eye view in the left half and a
right-eye view in the right half (1920x1200 each). When the glasses go back to 2D, the window
returns to normal.

**Console commands** (type in the window, press Enter):

| Command | Effect |
|---|---|
| `stereo` | toggle stereo (F3 also toggles; fn+F3 on a Mac laptop) |
| `stereo on` / `stereo off` | force on / off (`off` pauses automatic switching until `stereo on`) |
| `swap` | swap left and right eyes |
| `sep <deg>` | total eye-separation angle in degrees (default 3; larger = more depth) |
| `displays` | list connected displays (macOS) |
| `stereo help` | list these commands |

All existing controls work as before: arrow keys (left/right: z band; up/down: r,g,b bands),
`r<n>`, `g<n>`, `b<n>`, `z<n>` + Enter, mouse rotate/zoom/pan, Esc.

**Flags** (after the input file name): `--mono` (never switch automatically), `--stereo`
(start in stereo, even with no glasses: draws SBS in the normal window, for testing),
`--sep=<deg>`, `--swap`.

How it works: each eye uses the same orthographic projection as the mono view, with the eye's
view rotated by +/- sep/2 degrees about the vertical axis, so the plot looks the same but has
real depth. The mouse maps across the whole window onto one eye's view; the system cursor is
hidden and a small cursor is drawn in both eyes.

Files added: `sbs.h`, `sbs.cpp` (stereo rendering and commands), `sbs_display.h`,
`sbs_display.cpp` (finds the glasses display with macOS CoreGraphics, part of macOS).
Files changed: `dem.cpp`, `newzpr.cpp`, `newzpr.h`, `Makefile`.

## Backlog / future work

1. **Linux SBS:** rendering already works (`stereo on`, `--stereo`); missing is finding the
   glasses display and full-screening onto it (parse `xrandr --query` via `popen()`, or link
   `libXrandr`), in `sbs_display.cpp`.
2. **Software 2D/3D switching** via VITURE's SDK (optional; would add a closed vendor library).
3. **If full-screen lands on the wrong display on macOS:** dem prints a check after switching
   ("stereo window covers the glasses display: OK" or a NOTE); the fix would be a few lines of
   Objective-C to place a borderless window on the glasses' screen.
4. **Perspective stereo** (asymmetric frustum) as an opt-in mode; **convergence control**
   (zero-depth plane, currently the screen centre at depth 0).
