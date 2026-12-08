#pragma once
#ifndef SBS_DISPLAY_H
#define SBS_DISPLAY_H
/*
 * sbs_display.h - find XR glasses (e.g. VITURE Luma Pro) among the
 * connected displays, for side-by-side (SBS) stereo rendering.
 *
 * macOS: uses CoreGraphics (part of macOS, linked with
 *        -framework ApplicationServices). Nothing to install.
 * Linux: not implemented yet (see BACKLOG.md); the functions report
 *        "no glasses found" so the program behaves exactly as before.
 *
 * This file deliberately includes no OpenGL/GLUT headers.
 */

/* EDID vendor number reported by the VITURE Luma Pro on macOS
   (seen as vendor=3796 in both 2D and 3D mode). */
#define SBS_VITURE_VENDOR 3796u

struct SBSDisplay{
  int found;          /* 1 if a candidate XR display was found          */
  int sbs;            /* 1 if it is currently in a side-by-side mode    */
  unsigned int id;    /* OS display id                                  */
  unsigned int vendor;
  unsigned int model;
  int x, y;           /* top-left, global desktop coordinates (points)  */
  int w, h;           /* size in points                                 */
  int pxw, pxh;       /* size in physical pixels                        */
  int mirrored;       /* 1 if part of a mirror set                      */
};

/* Print every connected display (id, vendor, size, flags). Returns count. */
int sbsListDisplays();

/* Look for XR glasses. Returns 1 and fills *d if found (2D or SBS). */
int sbsFindGlasses(SBSDisplay * d);

/* Look for VITURE apps (Immersive 3D, SpaceWalker) that would compete
   for the glasses. Writes their process lines into buf; returns 1 if any. */
int sbsCompetingApps(char * buf, int n);

#endif
