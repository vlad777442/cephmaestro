PAPER_DIR = paper
MAIN = main
LATEX = pdflatex
PYTHON = ../venv/bin/python

FIGURES = \
	$(PAPER_DIR)/fig_architecture.pdf \
	$(PAPER_DIR)/fig_control_loop.pdf \
	$(PAPER_DIR)/fig_eval_summary.pdf

.PHONY: all clean figures

all: $(PAPER_DIR)/$(MAIN).pdf

figures: $(FIGURES)

$(PAPER_DIR)/fig_architecture.pdf: $(PAPER_DIR)/fig_architecture.tex
	cd $(PAPER_DIR) && $(LATEX) fig_architecture

$(PAPER_DIR)/fig_control_loop.pdf: $(PAPER_DIR)/fig_control_loop.tex
	cd $(PAPER_DIR) && $(LATEX) fig_control_loop

$(PAPER_DIR)/fig_eval_summary.pdf: $(PAPER_DIR)/fig_eval_summary.py evaluation_results/run_20260525_031322/summary_20260525_031322.txt
	cd $(PAPER_DIR) && $(PYTHON) fig_eval_summary.py

$(PAPER_DIR)/$(MAIN).pdf: $(PAPER_DIR)/$(MAIN).tex $(PAPER_DIR)/tables.tex $(FIGURES)
	cd $(PAPER_DIR) && $(LATEX) $(MAIN) && $(LATEX) $(MAIN)

clean:
	cd $(PAPER_DIR) && rm -f *.aux *.bbl *.blg *.log *.out *.pdf *.fls *.fdb_latexmk *.synctex.gz
