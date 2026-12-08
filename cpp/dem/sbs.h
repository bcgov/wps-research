#pragma once
#ifndef SBS_H
#define SBS_H
/*
 * sbs.h - side-by-side (SBS) stereo rendering for XR glasses
 *         (VITURE Luma Pro: 3840x1200 in 3D mode = 1920x1200 per eye).
 *
 * With stereo off (the default unless glasses in 3D mode are found), the
 * program renders exactly as before.
 *
 * Stereo on: the window goes full-screen on the glasses' display and the
 * scene is drawn twice, left eye in the left half and right eye in the right
 * half, using the same orthographic projection as the mono view. Each eye's
 * view is rotated by +/- sep/2 degrees about the vertical axis, giving real
 * binocular depth while keeping the look of the plot.
 *
 * Console commands (type in the window, press Enter):
 *   stereo        toggle stereo            (F3 also toggles)
 *   stereo on     force stereo on
 *   stereo off    stereo off (and stop auto-switching until "stereo on")
 *   swap          swap left/right eyes
 *   sep <deg>     total eye separation angle in degrees (default 3)
 *   displays      list connected displays
 *   stereo help   list these commands
 *
 * Command-line flags (after the input file name):
 *   --mono        never switch to stereo automatically
 *   --stereo      start in stereo even if no glasses are found
 *   --sep=<deg>   eye separation angle in degrees
 *   --swap        start with the eyes swapped
 */

extern int sbsEnabled;   /* 1 while drawing in side-by-side stereo */
extern float sbsSep;     /* total eye separation angle, degrees    */
extern int sbsSwap;      /* 1 = left/right swapped                 */

/* Call once after glutCreateWindow() and zprInit(). Parses the flags above
   and, on macOS, switches to stereo automatically if glasses in 3D mode are
   connected (and keeps watching for them to be switched to 3D or back). */
void sbsInit(int argc, char ** argv);

void sbsOn(int manual);
void sbsOff(int manual);
void sbsToggle();

/* Handle a console command; returns 1 if it was a stereo command. */
int sbsCommand(const char * s);

/* Draw one stereo frame: scene() once per eye (with the eye's rotation applied
   on top of the current modelview), then overlay(eyeWidth, height) once per
   eye in that eye's viewport, then a mouse cursor. The caller clears the
   buffers before and swaps them after. */
void sbsDisplay(void (*scene)(void), void (*overlay)(int w, int h));

#endif
