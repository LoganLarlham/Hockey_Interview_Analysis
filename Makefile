PYTHON ?= python3
CLI = $(PYTHON) -m scripts.cli --config config/project.yaml

.PHONY: manifest captions download_audio transcribe diarize normalize segment metrics export report sync_site all

manifest:
	$(CLI) manifest

captions:
	$(CLI) captions

download_audio:
	$(CLI) download_audio

transcribe:
	$(CLI) transcribe

diarize:
	$(CLI) diarize

normalize:
	$(CLI) normalize

segment:
	$(CLI) segment

metrics:
	$(CLI) metrics

export:
	$(CLI) export

report:
	$(CLI) report

sync_site:
	$(CLI) sync_site

all:
	$(CLI) all
