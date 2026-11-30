text = open("Makefile").read()
cut = text.find("# --- dataset preparation")
if cut == -1:
  text += (
      "\nMAT_SRC ?= data\nDATA_DIR ?= data\n\ndata:\n\t@python3"
      ' tools/mat2tsne.py all --src "$(MAT_SRC)"\n'
  )
else:
  text = text[:cut] + (
      "# --- dataset preparation ---\nMAT_SRC ?= data\nDATA_DIR ?="
      ' data\n\ndata:\n\t@if [ -f "$(DATA_DIR)/k49_norm_10NN/W.csr" ] &&'
      ' \\\n\t    [ -f "$(DATA_DIR)/com-Amazon/W.csr" ] && \\\n\t    [ -f'
      ' "$(DATA_DIR)/coPapersDBLP/W.csr" ]; then \\\n\t\techo "Converted'
      ' datasets already present in $(DATA_DIR)/"; \\\n\telse \\\n\t\t'
      'python3 tools/mat2tsne.py all --src "$(MAT_SRC)"; \\\n\tfi\n'
  )
open("Makefile", "w").write(text)
