# Memory

This package contains the baseline memory system for Melampo.

It separates:

- episodic memory for prior cases
- semantic memory for grounded knowledge
- knowledge graph access for structured relations

Future retrieval and grounding layers should build on these interfaces.

It also holds the reader built before the one procedure of reading (December 2026): the anatomical linker, the
Kintsch reader, the finding owner and the claims reading (`MELAMPO_REPORT_READER=anatomy`, kept to measure the
change), and the memory of verified examples with the reading manual (`reading_memory.py`, `data/reading/`).
Since 12 December 2026 that knowledge -- the manual, the verified examples, the atlas of UBERON -- is given to the
interpreters of the one procedure (`reading/knowledge.py`).
