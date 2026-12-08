/*
 * sbs.cpp - side-by-side stereo for XR glasses. See sbs.h.
 */
#include "newzpr.h"
#include "sbs.h"
#include "sbs_display.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

int sbsEnabled = 0;
float sbsSep = 3.0f;
int sbsSwap = 0;

static int autoMode = 1;     /* switch to stereo automatically when glasses go 3D */
static int forceStart = 0;   /* --stereo */
static int userOff = 0;      /* user typed "stereo off": no auto switching       */
static int moved = 0;        /* window was moved/full-screened onto the glasses  */
static int savedX, savedY, savedW, savedH;
static int gen = 0;          /* invalidates pending timers when state changes    */
static int hinted2D = 0;
static int curX = -1, curY = -1; /* cursor position in eye coordinates          */
static SBSDisplay target;

#define POLL_MS 2000

static void printHelp(){
  printf("stereo commands (type in the window, then Enter):\n"
         "  stereo | stereo on | stereo off   toggle / on / off   (F3 toggles)\n"
         "  swap                              swap left and right eyes\n"
         "  sep <deg>                         eye separation angle (now %.2f)\n"
         "  displays                          list connected displays\n", sbsSep);
  fflush(stdout);
}

static void hint2D(){
  printf("XR glasses found in 2D mode. To use stereo: press and hold the right-arm\n"
         "button (R1) on the glasses for ~3 s to switch them to 3D (SBS) mode.\n");
  if(autoMode && !userOff) printf("Stereo will start automatically when they switch.\n");
  else printf("Then type: stereo on   (and press Enter)\n");
  fflush(stdout);
}

static void warnApps(){
  char buf[2048];
  if(sbsCompetingApps(buf, sizeof(buf))){
    printf("WARNING: VITURE software appears to be running and may take over the\n"
           "glasses (turn off Immersive 3D / quit SpaceWalker for true stereo):\n%s", buf);
    fflush(stdout);
  }
}

/* ---------------------------------------------------------------- timers */

static void verifyTimer(int v){
  if(v != gen || !sbsEnabled || !moved) return;
  int x = glutGet(GLUT_WINDOW_X), y = glutGet(GLUT_WINDOW_Y);
  int w = glutGet(GLUT_WINDOW_WIDTH), h = glutGet(GLUT_WINDOW_HEIGHT);
  printf("stereo window: %dx%d at (%d,%d); glasses display: %dx%d at (%d,%d)\n",
         w, h, x, y, target.w, target.h, target.x, target.y);
  if(w != target.w || h != target.h){
    printf("NOTE: the window does not exactly cover the glasses display, so the two\n"
           "eye images may not line up. Drag the window onto the glasses display and\n"
           "type: stereo off   then   stereo on\n");
  }
  else printf("stereo window covers the glasses display: OK\n");
  if(target.mirrored){
    printf("NOTE: the glasses are mirroring another display. This works if the mirrored\n"
           "desktop is 3840x1200; 'extended display' is recommended.\n");
  }
  fflush(stdout);
}

static void fullscreenTimer(int v){
  if(v != gen || !sbsEnabled || !moved) return;
  glutFullScreen();
  glutTimerFunc(1500, verifyTimer, v);
}

static void pollTimer(int v){
  SBSDisplay d;
  int have = sbsFindGlasses(&d);
  if(!sbsEnabled && !userOff && have && d.sbs){
    printf("XR glasses in 3D (SBS) mode detected.\n");
    sbsOn(0);
  }
  else if(sbsEnabled && moved && !(have && d.sbs)){
    printf("XR glasses no longer in 3D (SBS) mode: back to normal view.\n");
    sbsOff(0);
  }
  else if(!sbsEnabled && have && !d.sbs && !hinted2D){
    hinted2D = 1;
    hint2D();
  }
  fflush(stdout);
  glutTimerFunc(POLL_MS, pollTimer, 0);
}

static void startTimer(int v){
  if(forceStart){
    sbsOn(1);
  }
  else if(autoMode){
    SBSDisplay d;
    if(sbsFindGlasses(&d)){
      if(d.sbs) sbsOn(0);
      else{ hinted2D = 1; hint2D(); }
    }
  }
#ifdef __APPLE__
  if(autoMode) glutTimerFunc(POLL_MS, pollTimer, 0);
#endif
}

/* ------------------------------------------------------------- callbacks */

static void passiveMotion(int x, int y){
  if(!sbsEnabled) return;
  curX = x / 2; /* whole window width maps onto one eye's width */
  curY = y;
  glutPostRedisplay();
}

/* ------------------------------------------------------------ public API */

void sbsInit(int argc, char ** argv){
  int i;
  for(i = 1; i < argc; i++){
    if(!strcmp(argv[i], "--mono")) autoMode = 0;
    else if(!strcmp(argv[i], "--stereo")) forceStart = 1;
    else if(!strcmp(argv[i], "--swap")) sbsSwap = 1;
    else if(!strncmp(argv[i], "--sep=", 6)) sbsSep = (float)atof(argv[i] + 6);
  }
  glutPassiveMotionFunc(passiveMotion); /* F3 is handled in dem.cpp's special() */
  glutTimerFunc(200, startTimer, 0);
}

void sbsOn(int manual){
  if(manual) userOff = 0;
  if(sbsEnabled) return;

  SBSDisplay d;
  int have = sbsFindGlasses(&d);

  if(have && d.sbs){
    warnApps();
    printf("Stereo ON: XR display %u (vendor %u) %dx%d px at (%d,%d) -> %dx%d per eye\n",
           d.id, d.vendor, d.pxw, d.pxh, d.x, d.y, d.pxw / 2, d.pxh);
    if(!moved){
      savedX = glutGet(GLUT_WINDOW_X);
      savedY = glutGet(GLUT_WINDOW_Y);
      savedW = glutGet(GLUT_WINDOW_WIDTH);
      savedH = glutGet(GLUT_WINDOW_HEIGHT);
    }
    target = d;
    moved = 1;
    glutPositionWindow(d.x + 40, d.y + 40);       /* onto the glasses display  */
    glutTimerFunc(500, fullscreenTimer, ++gen);   /* then full-screen it there */
  }
  else{
    if(!manual) return;
    if(have) hint2D();
    else printf("No XR glasses in 3D (SBS) mode found.\n");
    printf("Stereo ON in the current window (side-by-side, for testing).\n");
  }

  sbsEnabled = 1;
  zprStereo = 1;
  curX = curY = -1;
  glutSetCursor(GLUT_CURSOR_NONE); /* a cursor is drawn in both eyes instead */
  zprApplyReshape();
  glutPostRedisplay();
  printf("Type 'stereo help' + Enter for stereo commands.\n");
  fflush(stdout);
}

void sbsOff(int manual){
  if(manual) userOff = 1;
  if(!sbsEnabled) return;
  sbsEnabled = 0;
  zprStereo = 0;
  gen++;
  glutSetCursor(GLUT_CURSOR_INHERIT);
  if(moved){
    moved = 0;
    glutReshapeWindow(savedW, savedH); /* also leaves full-screen */
    glutPositionWindow(savedX, savedY);
  }
  zprApplyReshape();
  glutPostRedisplay();
  printf("Stereo OFF%s\n", manual ? " (automatic switching paused until 'stereo on')" : "");
  fflush(stdout);
}

void sbsToggle(){
  if(sbsEnabled) sbsOff(1);
  else sbsOn(1);
}

int sbsCommand(const char * s){
  char c[256];
  int i, j = 0;
  /* lower-case copy, trimmed, single spaces */
  for(i = 0; s[i] && j < 255; i++){
    char ch = (char)tolower((unsigned char)s[i]);
    if(ch == ' ' || ch == '\t'){
      if(j > 0 && c[j - 1] != ' ') c[j++] = ' ';
    }
    else c[j++] = ch;
  }
  if(j > 0 && c[j - 1] == ' ') j--;
  c[j] = '\0';

  const char * a = c;
  if(!strncmp(a, "stereo ", 7)) a += 7;
  else if(!strncmp(a, "sbs ", 4)) a += 4;
  else if(!strcmp(a, "stereo") || !strcmp(a, "sbs")){ sbsToggle(); return 1; }
  else if(strcmp(a, "swap") && strncmp(a, "sep ", 4) && strcmp(a, "displays")) return 0;

  if(!strcmp(a, "on")) sbsOn(1);
  else if(!strcmp(a, "off")) sbsOff(1);
  else if(!strcmp(a, "help")) printHelp();
  else if(!strcmp(a, "swap")){
    sbsSwap = !sbsSwap;
    printf("eyes %s\n", sbsSwap ? "swapped" : "normal");
    glutPostRedisplay();
  }
  else if(!strncmp(a, "sep ", 4)){
    float v = (float)atof(a + 4);
    if(v < 0.f) v = 0.f;
    if(v > 20.f) v = 20.f;
    sbsSep = v;
    printf("eye separation: %.2f degrees\n", sbsSep);
    glutPostRedisplay();
  }
  else if(!strcmp(a, "displays")){
    printf("displays:\n");
    sbsListDisplays();
  }
  else{
    printHelp();
  }
  fflush(stdout);
  return 1;
}

/* ------------------------------------------------------------- rendering */

static void drawCursor(int w, int h){
  int x = curX, y = curY;
  if(_mouseLeft || _mouseMiddle || _mouseRight){ x = _mouseX; y = _mouseY; }
  if(x < 0 || y < 0) return;

  int lighting = glIsEnabled(GL_LIGHTING);
  int depth = glIsEnabled(GL_DEPTH_TEST);
  glDisable(GL_LIGHTING);
  glDisable(GL_DEPTH_TEST);

  glMatrixMode(GL_PROJECTION);
  glPushMatrix();
  glLoadIdentity();
  gluOrtho2D(0, w, h, 0); /* y down, like mouse coordinates */
  glMatrixMode(GL_MODELVIEW);
  glPushMatrix();
  glLoadIdentity();

  glColor3f(1, 1, 1);
  glBegin(GL_LINES);
  glVertex2f(x - 10, y); glVertex2f(x - 3, y);
  glVertex2f(x + 3, y);  glVertex2f(x + 10, y);
  glVertex2f(x, y - 10); glVertex2f(x, y - 3);
  glVertex2f(x, y + 3);  glVertex2f(x, y + 10);
  glEnd();

  glPopMatrix();
  glMatrixMode(GL_PROJECTION);
  glPopMatrix();
  glMatrixMode(GL_MODELVIEW);

  if(depth) glEnable(GL_DEPTH_TEST);
  if(lighting) glEnable(GL_LIGHTING);
}

void sbsDisplay(void (*scene)(void), void (*overlay)(int w, int h)){
  int W = glutGet(GLUT_WINDOW_WIDTH);
  int H = glutGet(GLUT_WINDOW_HEIGHT);
  int ew = W / 2;
  int e;
  GLdouble mv[16];

  glMatrixMode(GL_MODELVIEW);
  glGetDoublev(GL_MODELVIEW_MATRIX, mv); /* the ZPR (zoom/pan/rotate) view */

  for(e = 0; e < 2; e++){
    /* left eye looks from slightly left: rotate the world by +sep/2 */
    float s = (e == 0 ? 1.f : -1.f) * (sbsSwap ? -1.f : 1.f);
    glViewport(e * ew, 0, ew, H);
    glPushMatrix();
    glLoadIdentity();
    glRotatef(s * 0.5f * sbsSep, 0.f, 1.f, 0.f);
    glMultMatrixd(mv);
    scene();
    glPopMatrix();
    if(overlay) overlay(ew, H);
    drawCursor(ew, H);
  }
  /* leave the left-eye viewport active: ZPR mouse handling works in it */
  glViewport(0, 0, ew, H);
}
