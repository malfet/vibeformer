# Headless Digger Remastered core for RL (see README "Native env").
# Upstream Digger Remastered, pinned as the vendor/digger submodule; built unmodified.
DIGGER_SRC ?= $(abspath $(CURDIR)/../vendor/digger)
CC ?= cc
CFLAGS ?= -O2 -g -fPIC -std=gnu11 -w -I. -I$(DIGGER_SRC) -include compat.h
GAME_SRCS = drawing.c sprite.c input.c alpha.c \
            vgagrafx.c digger_math.c monster_obj.c digger_obj.c bullet_obj.c \
            game.c ini.c title_anim.c keyboard.c
OBJ = build/core.o build/digger_acc.o build/monster_acc.o build/bags_acc.o build/scores_acc.o build/platform.o build/hl_stubs.o \
      $(patsubst %.c,build/g_%.o,$(GAME_SRCS))

all: libdigger_core.dylib libdigger_vec.dylib

build/g_%.o: $(DIGGER_SRC)/%.c | build
	$(CC) $(CFLAGS) -Dmalloc=hl_malloc -Dfree=hl_free -c $< -o $@
build/core.o: core.c platform.c headless.h | build
	$(CC) $(CFLAGS) -c core.c -o $@
build/digger_acc.o: digger_acc.c headless.h | build
	$(CC) $(CFLAGS) -c digger_acc.c -o $@
build/monster_acc.o: monster_acc.c headless.h | build
	$(CC) $(CFLAGS) -c monster_acc.c -o $@
build/bags_acc.o: bags_acc.c headless.h | build
	$(CC) $(CFLAGS) -c bags_acc.c -o $@
build/scores_acc.o: scores_acc.c headless.h | build
	$(CC) $(CFLAGS) -Dmalloc=hl_malloc -Dfree=hl_free -c scores_acc.c -o $@
build/platform.o: platform.c headless.h | build
	$(CC) $(CFLAGS) -c platform.c -o $@
build/hl_stubs.o: hl_stubs.c | build
	$(CC) $(CFLAGS) -c hl_stubs.c -o $@
build:
	mkdir -p build

libdigger_core.dylib: $(OBJ)
	$(CC) -dynamiclib -o $@ $(OBJ) -lz -lm -Wl,-undefined,error

libdigger_vec.dylib: vec.c
	$(CC) -O2 -g -fPIC -std=gnu11 -dynamiclib -o $@ vec.c -lpthread

clean:
	rm -rf build *.dylib
