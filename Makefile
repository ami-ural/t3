# Makefile Т-3 рантайм — кросс-платформенная сборка libt3cpu.
#   macOS/Linux:  make            -> libt3cpu.dylib / libt3cpu.so
#   Windows (MinGW): mingw32-make  -> libt3cpu.dll
# Ядро матмулов выбирается по архитектуре: ARM -> tern_neon.c, x86-64 -> tern_x86.c.
# Переносимость: -DT3_PORTABLE отключает SIMD-ядра (чистый C, медленнее, но везде).

UNAME_S := $(shell uname -s)
MACHINE := $(shell uname -m)
CC ?= cc
CFLAGS ?= -O3 -fPIC -fno-strict-aliasing -Wall

SRC := t3_cpu_infer.c t3_half.h t3_portable.h
ifeq ($(MACHINE),arm64)
  SRC += tern_neon.c
else ifeq ($(MACHINE),aarch64)
  SRC += tern_neon.c
else
  SRC += tern_x86.c
  CFLAGS += -mavx2
endif

ifeq ($(UNAME_S),Darwin)
  OUT := libt3cpu.dylib
  SHARED := -dynamiclib
  LIBS :=
else ifeq ($(OS),Windows_NT)
  OUT := libt3cpu.dll
  SHARED := -shared
  LIBS := -static-libgcc
else
  OUT := libt3cpu.so
  SHARED := -shared
  LIBS := -lpthread
endif

all: $(OUT)

$(OUT): $(SRC)
	$(CC) $(CFLAGS) $(SHARED) -o $@ $(filter %.c,$(SRC)) $(LIBS)
	@echo "готово: $(OUT) ($(MACHINE), $(UNAME_S))"

clean:
	rm -f libt3cpu.dylib libt3cpu.so libt3cpu.dll

.PHONY: all clean
