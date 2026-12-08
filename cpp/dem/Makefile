OBJS = newzpr.o dem.o misc.o sbs.o sbs_display.o
CC = g++ -std=c++11
DEBUG = # -g  # uncomment the g for DEBUG mode
CFLAGS =  -c -w $(DEBUG) -O3 misc.h misc.cpp -march=native -ffast-math -funroll-loops -DNDEBUG
LFLAGS =  $(DEBUG) -lm -lpthread

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Linux)
    LFLAGS += -lGLEW -lGL -lGLU -lglut
endif
ifeq ($(UNAME_S),Darwin)
    # macOS: no GLEW (VBO functions are in the OpenGL framework); no -march=native (not supported by
    # every Apple clang on Apple Silicon); ApplicationServices finds the XR glasses display (sbs.h)
    CFLAGS =  -c -w $(DEBUG) -O3 misc.cpp -ffast-math -funroll-loops -DNDEBUG -DGL_SILENCE_DEPRECATION
    LFLAGS += -framework OpenGL -framework glut -framework ApplicationServices
    LINKV = -v # verbose link (shows the full linker command); remove once the macOS build is confirmed
endif

zpr: $(OBJS)
	$(CC)   $(OBJS) -o  dem  $(LFLAGS) $(LINKV)
newzpr.o: newzpr.cpp  newzpr.h
	$(CC) $(CFLAGS) newzpr.cpp
dem.o:  dem.cpp newzpr.h  newzpr.cpp sbs.h
	$(CC)       $(CFLAGS)   dem.cpp
sbs.o: sbs.cpp sbs.h sbs_display.h newzpr.h
	$(CC) $(CFLAGS) sbs.cpp
sbs_display.o: sbs_display.cpp sbs_display.h
	$(CC) $(CFLAGS) sbs_display.cpp
clean:
	rm -f *.o *.gch dem
