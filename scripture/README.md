# Full-text scripture retrieval

The input is the complete eng-web_vpl.txt file inside the local [World English Bible archive](https://ebible.org/Scriptures/eng-web_vpl.zip). This edition contains 81 books. The index builder preserves source order. Rows with no verse text are excluded at query time. books.json expands edition-specific identifiers into display names only.

## Run locally

1. Keep Python with numpy, onnxruntime, tokenizers and the local MiniLM ONNX files. See GENERATION.md for the required CPU language model.
2. From backend run python scripture/bible_index.py after replacing the corpus or encoder. Rebuilds are offline and can take several minutes. The index file is keyed by the SHA-256 of the verse text. Restart the API after a rebuild.
3. Run npm run start:dev in backend and npm run dev in frontend. Open http://127.0.0.1:3000. Nest listens on 127.0.0.1:3001.
4. With the index built, run python check_retrieval.py and python check_generation.py from backend. The coverage check independently encodes verses across all books and verifies chapter membership. It does not prove that a result is pastorally appropriate.

## Design

MiniLM converts the actual verse text into a vector for each source row. At request time, Qwen interprets the concern locally. MiniLM compares the original concern and its interpretation with the entire verse matrix. Terms generated for the current concern also contribute to ranking. The response reads the passage, reference and chapter from the same source row. No topic list, saved message, fixed keyword boost, preferred book or preassigned verse participates in scoring.

A similarity score measures language relatedness, not spiritual authority. Test emotionally similar situations with different roles, especially the distinction between causing harm and receiving it. Review ambiguous or unsupported matches before wider release.

## Ranking and confidence

See GENERATION.md for the current ranking pipeline. Adjust MIN_VERSE_SCORE for evaluation. Search results and applications must still be reviewed. The backend waits for a single generation session per message. Performance depends on available RAM and CPU.
## Urgent support (US-006)

The English browser and API rules bypass retrieval for explicit warning signs. Keep both safety.ts copies in sync. The local MiniLM screening step uses synthetic examples for indirect messages before the Bible index or Qwen is queried. It can miss danger or flag benign messages. Never rely on it for emergency monitoring. After the page loads, Get urgent help works without the API. Opening the panel places no calls. The South Africa contact list is in frontend/src/app/Support.tsx. Verify it before release and obtain a qualified safety review of the copy and routing. See https://www.westerncape.gov.za/local-government/know-who-you-can-call-emergency and https://www.saps.gov.za/services/cc_10111.php for emergency numbers.

Run npm test, npm run test:e2e and python check_safety.py in backend. Repeat offline and keyboard tests after changing the panel.


