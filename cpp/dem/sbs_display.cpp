/*
 * sbs_display.cpp - see sbs_display.h
 */
#include "sbs_display.h"
#include <stdio.h>
#include <string.h>

#ifdef __APPLE__
#include <ApplicationServices/ApplicationServices.h>

#define SBS_MAX_DISPLAYS 32

static void describe(CGDirectDisplayID id, SBSDisplay * d){
  CGRect r = CGDisplayBounds(id);
  memset(d, 0, sizeof(SBSDisplay));
  d->id = (unsigned int)id;
  d->vendor = (unsigned int)CGDisplayVendorNumber(id);
  d->model = (unsigned int)CGDisplayModelNumber(id);
  d->x = (int)r.origin.x;
  d->y = (int)r.origin.y;
  d->w = (int)r.size.width;
  d->h = (int)r.size.height;
  d->pxw = d->w;
  d->pxh = d->h;
  CGDisplayModeRef m = CGDisplayCopyDisplayMode(id);
  if(m){
    d->pxw = (int)CGDisplayModeGetPixelWidth(m);
    d->pxh = (int)CGDisplayModeGetPixelHeight(m);
    CGDisplayModeRelease(m);
  }
  d->mirrored = CGDisplayIsInMirrorSet(id) ? 1 : 0;
}

/* side-by-side full-width modes are ~3.2:1 (3840x1200) or ~3.56:1 (3840x1080) */
static int is_sbs_shape(const SBSDisplay * d){
  return d->pxh > 0 && d->pxw >= 3000 && (double)d->pxw / (double)d->pxh >= 3.0;
}

static int get_displays(CGDirectDisplayID * ids){
  /* "online" (not just "active") so glasses in a mirror set are seen too */
  uint32_t n = 0;
  if(CGGetOnlineDisplayList(SBS_MAX_DISPLAYS, ids, &n) != kCGErrorSuccess) return 0;
  return (int)n;
}

int sbsListDisplays(){
  CGDirectDisplayID ids[SBS_MAX_DISPLAYS];
  int n = get_displays(ids);
  int i;
  for(i = 0; i < n; i++){
    SBSDisplay d;
    describe(ids[i], &d);
    printf("  display %u: vendor=%u model=%u  %dx%d px (%dx%d pt) at (%d,%d)%s%s%s%s\n",
           d.id, d.vendor, d.model, d.pxw, d.pxh, d.w, d.h, d.x, d.y,
           CGDisplayIsBuiltin(ids[i]) ? "  built-in" : "",
           CGDisplayIsMain(ids[i]) ? "  main" : "",
           d.mirrored ? "  mirrored" : "",
           is_sbs_shape(&d) ? "  <-- side-by-side shape" : "");
  }
  fflush(stdout);
  return n;
}

int sbsFindGlasses(SBSDisplay * out){
  CGDirectDisplayID ids[SBS_MAX_DISPLAYS];
  int n = get_displays(ids);
  int i, best = -1, best_score = 0;
  SBSDisplay d, bestd;
  memset(&bestd, 0, sizeof(bestd));
  for(i = 0; i < n; i++){
    if(CGDisplayIsBuiltin(ids[i])) continue;
    describe(ids[i], &d);
    int score = 0;
    if(is_sbs_shape(&d)) score += 2;           /* glasses in 3D/SBS mode     */
    if(d.vendor == SBS_VITURE_VENDOR) score += 1; /* VITURE, in 2D or 3D mode */
    if(score > best_score){
      best_score = score;
      best = i;
      bestd = d;
      bestd.sbs = is_sbs_shape(&d);
    }
  }
  if(best < 0) return 0;
  bestd.found = 1;
  if(out) *out = bestd;
  return 1;
}

int sbsCompetingApps(char * buf, int n){
  /* the [x] in each pattern stops pgrep matching the shell that runs it */
  FILE * f = popen("pgrep -ilf '[i]mmersive 3d|[s]pacewalker' 2>/dev/null", "r");
  if(!f) return 0;
  int used = 0, any = 0;
  char line[512];
  if(buf && n > 0) buf[0] = '\0';
  while(fgets(line, sizeof(line), f)){
    int len = (int)strlen(line);
    any = 1;
    if(buf && used + len < n - 1){
      memcpy(buf + used, line, len);
      used += len;
      buf[used] = '\0';
    }
  }
  pclose(f);
  return any;
}

#else
/* Linux / other: SBS display detection not implemented yet (BACKLOG.md). */

int sbsListDisplays(){
  printf("  display listing is only implemented on macOS for now\n");
  fflush(stdout);
  return 0;
}

int sbsFindGlasses(SBSDisplay * d){
  if(d) memset(d, 0, sizeof(SBSDisplay));
  return 0;
}

int sbsCompetingApps(char * buf, int n){
  if(buf && n > 0) buf[0] = '\0';
  return 0;
}
#endif
