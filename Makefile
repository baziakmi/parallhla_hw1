# Strict C99 build.  Recipe lines start with a TAB.
CC_seq      ?= gcc
CC_omp      ?= gcc
CC_pthreads ?= gcc
CC_cilk     ?= $(firstword $(wildcard /opt/opencilk/bin/clang) clang)   # override: make cilk CC_cilk=/path/to/opencilk/bin/clang

EXTRA_CFLAGS ?=
BASE := -std=c99 -pedantic -O3 -march=native -Wall -Wextra -Iinclude \
        -D_POSIX_C_SOURCE=200809L -ffp-contract=off $(EXTRA_CFLAGS)
ifeq ($(DEBUG),1)
BASE := -std=c99 -pedantic -O0 -g -fsanitize=address,undefined -Wall -Wextra -Iinclude \
        -D_POSIX_C_SOURCE=200809L -ffp-contract=off
endif

FLAGS_seq      := $(BASE) -DBACKEND_SEQ
FLAGS_omp      := $(BASE) -DBACKEND_OMP -fopenmp
FLAGS_pthreads := $(BASE) -DBACKEND_PTHREADS -pthread $(if $(filter 1,$(ATOMICS)),-DTSNE_ATOMICS)
FLAGS_cilk     := $(BASE) -DBACKEND_CILK -fopencilk -Wno-pass-failed -Wno-newline-eof
LIBS_seq      := -lm
LIBS_omp      := -lm -fopenmp
LIBS_pthreads := -lm -pthread
LIBS_cilk     := -lm -fopencilk
ifeq ($(DEBUG),1)
LIBS_seq += -fsanitize=address,undefined
LIBS_omp += -fsanitize=address,undefined
LIBS_pthreads += -fsanitize=address,undefined
endif

SRC_LIB  := src/common/csr.c src/common/io.c src/common/quadtree.c src/common/verify.c src/common/gen_synth.c
SRC_MAIN := src/main.c src/common/pipeline.c
SRC_seq      := src/backends/seq.c
SRC_omp      := src/backends/omp.c
SRC_pthreads := src/backends/pthreads.c
SRC_cilk     := src/backends/cilk.c

BACKENDS := seq omp pthreads cilk
BIN      ?= bin
BUILD    ?= build
.PHONY: all clean test test-omp test-pthreads test-cilk tools data convert-data $(BACKENDS)
all: seq omp pthreads tools         # cilk is added in Phase 5 (opt-in: needs OpenCilk clang)

define BACKEND_RULES
$(1): $(BIN)/tsne_$(1)
$(1)_OBJ := $$(patsubst %.c,$(BUILD)/$(1)/%.o,$(SRC_MAIN) $(SRC_LIB) $(SRC_$(1)))
$(BIN)/tsne_$(1): $$($(1)_OBJ)
	@mkdir -p $(BIN)
	$$(CC_$(1)) $$^ -o $$@ $$(LIBS_$(1))
$(BUILD)/$(1)/%.o: %.c
	@mkdir -p $$(dir $$@)
	$$(CC_$(1)) $$(FLAGS_$(1)) -MMD -MP -c $$< -o $$@
-include $$($(1)_OBJ:.o=.d)
endef
$(foreach b,$(BACKENDS),$(eval $(call BACKEND_RULES,$(b))))

# --- tools & tests (built with the sequential backend's toolchain/flags) ---
SELFTEST_OBJ := $(patsubst %.c,$(BUILD)/seq/%.o,src/selftest.c src/common/pipeline.c $(SRC_LIB) src/backends/seq.c)
GEN_OBJ      := $(patsubst %.c,$(BUILD)/seq/%.o,tools/gen_data.c $(SRC_LIB))
$(BIN)/tsne_selftest: $(SELFTEST_OBJ)
	@mkdir -p $(BIN)
	$(CC_seq) $^ -o $@ $(LIBS_seq)
SELFTEST_OMP_OBJ := $(patsubst %.c,$(BUILD)/omp/%.o,src/selftest.c src/common/pipeline.c $(SRC_LIB) src/backends/omp.c)
$(BIN)/tsne_selftest_omp: $(SELFTEST_OMP_OBJ)
	@mkdir -p $(BIN)
	$(CC_omp) $^ -o $@ $(LIBS_omp)
SELFTEST_PT_OBJ := $(patsubst %.c,$(BUILD)/pthreads/%.o,src/selftest.c src/common/pipeline.c $(SRC_LIB) src/backends/pthreads.c)
$(BIN)/tsne_selftest_pthreads: $(SELFTEST_PT_OBJ)
	@mkdir -p $(BIN)
	$(CC_pthreads) $^ -o $@ $(LIBS_pthreads)
SELFTEST_CILK_OBJ := $(patsubst %.c,$(BUILD)/cilk/%.o,src/selftest.c src/common/pipeline.c $(SRC_LIB) src/backends/cilk.c)
$(BIN)/tsne_selftest_cilk: $(SELFTEST_CILK_OBJ)
	@mkdir -p $(BIN)
	$(CC_cilk) $^ -o $@ $(LIBS_cilk)
$(BIN)/tsne_gen: $(GEN_OBJ)
	@mkdir -p $(BIN)
	$(CC_seq) $^ -o $@ $(LIBS_seq)
$(BIN)/stream_triad: tools/stream_triad.c
	@mkdir -p $(BIN)
	$(CC_omp) -std=c99 -pedantic -O3 -march=native -Wall -Wextra -D_POSIX_C_SOURCE=200809L -fopenmp $< -o $@ -lm
$(BIN)/tsne_cmp: tools/tsne_cmp.c
	@mkdir -p $(BIN)
	$(CC_seq) -std=c99 -pedantic -O2 -Wall -Wextra -D_POSIX_C_SOURCE=200809L $< -o $@ -lm
-include $(SELFTEST_OBJ:.o=.d) $(GEN_OBJ:.o=.d) $(SELFTEST_OMP_OBJ:.o=.d) $(SELFTEST_PT_OBJ:.o=.d) $(SELFTEST_CILK_OBJ:.o=.d)

tools: $(BIN)/tsne_gen $(BIN)/tsne_cmp $(BIN)/stream_triad
test: $(BIN)/tsne_selftest
	./$(BIN)/tsne_selftest
test-pthreads: $(BIN)/tsne_selftest_pthreads
	for p in 1 2 4 7; do TSNE_THREADS=$$p ./$(BIN)/tsne_selftest_pthreads | tail -1 || exit 1; done
test-cilk: $(BIN)/tsne_selftest_cilk
	for p in 1 2 4 7; do CILK_NWORKERS=$$p TSNE_THREADS=$$p ./$(BIN)/tsne_selftest_cilk | tail -1 || exit 1; done
test-omp: $(BIN)/tsne_selftest_omp
	for p in 1 2 4 7; do TSNE_THREADS=$$p ./$(BIN)/tsne_selftest_omp | tail -1 || exit 1; done
clean:
	rm -rf $(BUILD) $(BIN)

# --- dataset preparation (uses existing repo data/ if already converted) ---
MAT_SRC ?= mat_data
DATA_DIR ?= data

data:
	@if [ -f "$(DATA_DIR)/k49_norm_10NN/W.csr" ] && \
	    [ -f "$(DATA_DIR)/com-Amazon/W.csr" ] && \
	    [ -f "$(DATA_DIR)/coPapersDBLP/W.csr" ]; then \
		echo "Converted datasets already present in $(DATA_DIR)/"; \
	else \
		python3 tools/mat2tsne.py all --src "$(MAT_SRC)"; \
	fi

convert-data:
	python3 tools/mat2tsne.py all --src "$(MAT_SRC)"
```[cite: 1]

### How to Use & Verify

1. **Save the `Makefile`:** Replace your existing `Makefile` with the contents above, making sure recipe lines start with **real tab characters** (`\t`), not spaces.
   *Verification:* Running `make -n all` prints the compiler commands without syntax or missing-separator errors.
2. **Check or convert data:** Run `make data` when `data/` already contains the converted datasets from your repo[cite: 2], or run `make convert-data MAT_SRC=/path/to/mat/files` if you ever need to force re-conversion from raw `.mat` files.
   *Verification:* `make data` prints `Converted datasets already present in data/` when `W.csr` exists in all three dataset folders.
3. **Build and validate:** Run `make` followed by your validation command (`python3 tools/bench.py validate --datasets k49_norm_10NN,com-Amazon,coPapersDBLP --threads 4`).
   *Verification:* Binaries appear under `bin/` and `results/validation.md` is generated.

<ElicitationsGroup message="If you hit any issues with the Makefile or datasets:">
  <Elicitation label="Missing separator error" query="Make says missing separator near the recipe line. How do I fix tabs in the Makefile?"/>
  <Elicitation label="Different dataset filenames" query="My data folder uses different subfolder or file names than W.csr. How should I update the check?"/>
  <Elicitation label="Validation fails on data" query="Make data sees the files, but tools/bench.py validate gives an error. What should I check?"/>
</ElicitationsGroup>
