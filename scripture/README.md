# Full-text scripture retrieval

The input is the complete eng-web_vpl.txt file inside the local [World English Bible archive](https://ebible.org/Scriptures/eng-web_vpl.zip). This edition contains 81 books. The index builder preserves source order. Rows with no verse text are excluded at query time. books.json expands edition-specific identifiers into display names only.

## Run locally

1. Keep Python with numpy, torch, sentence-transformers and the existing local sentence-transformers/all-MiniLM-L6-v2 cache. See GENERATION.md for the optional CPU language model.
2. From backend run python scripture/bible_index.py after replacing the corpus or encoder. Rebuilds are offline and can take several minutes. The index file is keyed by the SHA-256 of the verse text. Restart the API after a rebuild.
3. Run npm run start:dev in backend and npm run dev in frontend. Open http://127.0.0.1:3000. Nest listens on 127.0.0.1:3001.
4. With the index built, run python check_retrieval.py and python check_generation.py from backend. The coverage check independently encodes verses across all books and verifies chapter membership. It does not prove that a result is pastorally appropriate.

## Design

MiniLM converts the actual verse text into a vector for each source row. At request time, Qwen interprets the concern locally. MiniLM compares the original concern and its interpretation with the entire verse matrix. The raw concern remains available if interpretation fails. The response reads the passage, reference and chapter from the same source row. No topic list, saved message, keyword boost, preferred book or preassigned verse participates in scoring.

A similarity score measures language relatedness, not spiritual authority. Test emotionally similar situations with different roles, especially the distinction between causing harm and receiving it. Review ambiguous or unsupported matches before wider release.

## Ranking and confidence

Qwen extracts concepts from the message and suggests relevant virtues dynamically. Each phrase is embedded, with no term-to-reference dictionary. The score uses a weighted average of the original text, mean concern similarity and mean guidance similarity. Highly similar source quotations use direct matching. Introductory lines ending in a colon are downweighted, not excluded. MIN_GUIDANCE_SCORE and MIN_VERSE_SCORE can be adjusted for local evaluation. These are engineering settings, not guaranteed relevance. A single extracted concept can trigger a clarification or no-match result. Very short but valid concerns may require more detail.

The AI paraphrases the verse separately before producing a suggested practical step. Generated text is fallible. Only the source passage is authoritative. The generation process takes several CPU passes per request.
