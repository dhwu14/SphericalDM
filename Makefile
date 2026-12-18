CC ?= cc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wpedantic -ffp-contract=off
LDLIBS = -lm
all: SphericalDM
SphericalDM: SphericalDM.c
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)
clean:
	rm -f SphericalDM
.PHONY: all clean

test:
	$(CC) $(CFLAGS) tests/test_pairing.c -o test_pairing $(LDLIBS)
	./test_pairing
	rm -f test_pairing
.PHONY: test
