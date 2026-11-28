# SPDX-License-Identifier: Apache-2.0
# Builds strictly into /tmp/sililoop_build/ so the source tree stays 0-ELF, 0-weights, 0-__pycache__.

SHELL := /bin/bash
.SHELLFLAGS := -euo pipefail -c

CC       ?= gcc
CXX      ?= g++
PYTHON   ?= python3
BUILD_DIR := /tmp/sililoop_build

CFLAGS   := -O3 -std=c11 -Wall -Wextra -Werror
CXXFLAGS := -O3 -std=c++20 -Wall -Wextra -Werror

.PHONY: all compile-c11 compile-cpp compile-cpu test-cpu test-3mode clean

all: test-cpu

$(BUILD_DIR):
	@mkdir -p /tmp/sililoop_build

compile-c11: $(BUILD_DIR)
	CUDA_VISIBLE_DEVICES="" $(CC) $(CFLAGS) -Iinclude tests/sililoop_c11_test.c -lm -o /tmp/sililoop_build/sililoop_c11_test

compile-cpp: $(BUILD_DIR)
	CUDA_VISIBLE_DEVICES="" $(CXX) $(CXXFLAGS) -Iinclude tests/sililoop_cpp_selftest.cpp -lm -o /tmp/sililoop_build/sililoop_cpp_selftest

compile-cpu: compile-c11 compile-cpp

test-cpu: compile-cpu
	CUDA_VISIBLE_DEVICES="" /tmp/sililoop_build/sililoop_c11_test
	CUDA_VISIBLE_DEVICES="" /tmp/sililoop_build/sililoop_cpp_selftest
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B tests/test_sililoop_cpu.py
	$(MAKE) clean

test-3mode: compile-cpu
	CUDA_VISIBLE_DEVICES="" /tmp/sililoop_build/sililoop_c11_test
	CUDA_VISIBLE_DEVICES="" /tmp/sililoop_build/sililoop_cpp_selftest
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B tests/test_sililoop_cpu.py > /tmp/sililoop_build/out_b.json
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -O -B tests/test_sililoop_cpu.py > /tmp/sililoop_build/out_ob.json
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B -W error tests/test_sililoop_cpu.py > /tmp/sililoop_build/out_werr.json
	cmp -s /tmp/sililoop_build/out_b.json /tmp/sililoop_build/out_ob.json
	cmp -s /tmp/sililoop_build/out_b.json /tmp/sililoop_build/out_werr.json
	cat /tmp/sililoop_build/out_b.json
	$(MAKE) clean

clean:
	rm -f /tmp/sililoop_build/sililoop_c11_test \
	      /tmp/sililoop_build/sililoop_cpp_selftest \
	      /tmp/sililoop_build/out_b.json \
	      /tmp/sililoop_build/out_ob.json \
	      /tmp/sililoop_build/out_werr.json
	@rmdir /tmp/sililoop_build 2>/dev/null || true
