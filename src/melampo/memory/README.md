# Memory

This package contains the baseline memory system for Melampo.

It separates:

- episodic memory for prior cases
- semantic memory for grounded knowledge
- knowledge graph access for structured relations

Future retrieval and grounding layers should build on these interfaces.

It also holds the anatomical linker and the Kintsch reader, which give the sites of a card afterwards, and the
reading manual (`reading_memory.py`, `data/reading/manual.md`), given to the interpreters of the one procedure
(`reading/knowledge.py`). The finding owner, the claims reading and the memory of verified examples were removed
on 15 December 2026 with the reader before the one procedure.
