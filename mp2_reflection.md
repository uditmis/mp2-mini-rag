# MP2 Reflection

## Results summary

|ID|Story|Source-match|Facts matched|Latency|
|-|-|-|-|-|
|q1|Red-Headed League|✓|2/5|4000 ms|
|q2|Speckled Band|✓|**0/6**|3988 ms|
|q3|Blue Carbuncle|✓|1/3|2324 ms|
|q4|Engineer's Thumb|✓|4/4|2611 ms|
|q5|Scandal in Bohemia|✓|4/4|3160 ms|

* **Source-match: 2/2 predefined, 3/3 learner (5/5 overall).**
* Corpus: 5 Sherlock Holmes summaries → 80 chunks (13 / 17 / 14 / 18 / 18) across 36 detected sections.
* Stack: `text-embedding-3-small` + `gpt-4o-mini` (temperature 0) via the course OpenAI endpoint; Qdrant in embedded local mode; dense top-k = 3.
* Full output: `mp2\_validation.txt`.

## What worked

**Section-aware chunking produced readable, accurate citations.** The summaries use short header lines with no full stop ("The Vigil", "The Coining Operation"). Treating those as section boundaries, and never letting a chunk cross one, gave every chunk a single section label. Each answer therefore cites a specific place such as *\[The Adventure of the Speckled Band — The Death of Julia Stoner]*, not just a filename.

The two questions I designed to need information from two different sections both scored 4/4:

* **q4:** the press's cover story is in *The Mysterious Engagement*; the counterfeit half-crowns and "Doctor Becher" are only in *The Coining Operation*.
* **q5:** the hiding place is in *The Execution*; what replaced it is in *Irene Adler Wins*.

In q5 the distractor I expected didn't cause a problem. "Bell-pull" also appears in the Speckled Band (the dummy bell-rope), but no Speckled Band chunk was retrieved. I think prefixing each embedding input with "Story title — Section" helped here.

## What didn't work

**1. q2 (predefined): right story, wrong part of it, so 0/6 facts.** All three retrieved chunks came from the same section, *The Death of Julia Stoner*. The question's wording ("What killed Julia Stoner…") matches that section almost word for word. The actual answer (swamp adder, bell-rope, ventilator, Doctor Roylott training the snake) is in *Holmes Investigates*, *The Vigil* and *The Explanation*, and none of those reached the top 3.

The model answered that the cause was "initially undetermined" and was "discovered" through Julia's last words, "It was the band!". This is faithful to the excerpts but doesn't answer the question. The validator still marks it ✓, because it only checks that the right story was cited.

**2. q3 (my question): wrong owner.** The answer said the owner was **Henry Baker**, using the "For Mrs Henry Baker" card on the goose. The correct owner of the gem is the **Countess of Morcar**. There were two causes:

* My question was ambiguous: "its rightful owner" can refer to the goose or the gem.
* The chunk that names the Countess (*The Carbuncle* / *The Theft at the Cosmopolitan*) was not retrieved. The model got two *The Hat and the Goose* chunks and one *James Ryder Confesses* chunk.

So 1/3 facts here reflects a genuinely wrong answer, not just different wording.

**3. q1, 2/5 facts.** Both names (Vincent Spaulding / John Clay) were found, but not the white trouser-knee patches or the list of crimes, which sit in neighbouring chunks.

## What I'd change

1. **Stop retrieving near-duplicate chunks from the same section.** In both q2 and q3, two or three of the three slots went to the same section. I would retrieve the top 10, then keep the best chunk per section (or use MMR) before taking 3. In q2 that would have freed two slots for *The Vigil* and *The Explanation*.
2. **Raise k to 5 for multi-part questions** ("what … and how …"). Both of my failures were two-part questions where the second part lives in a different section.
3. **Report facts matched alongside source match.** Source-match said 5/5, but q2 didn't answer its question and q3 was wrong. A check that fails when facts matched is 0, or below 50%, would have caught both.
4. **Write unambiguous questions.** q3 should say "who owned the gem" rather than "its rightful owner".

## One surprise

**gpt-4o-mini didn't use its own knowledge of the story.** The model almost certainly knows "The Speckled Band" ends with a swamp adder; it is one of the best-known Holmes stories. Yet in q2, given three excerpts that never mention a snake, it stuck to the excerpts and did not name the adder. I had expected the opposite (the FAQ warns about this).

The "use ONLY the provided excerpts" prompt plus temperature 0 kept the answer grounded. The result is a strictly grounded answer that is incomplete, rather than a complete one taken from training data. That moved my attention from the generator to the retriever: in this pipeline, wrong or incomplete answers came from retrieval, not from the model inventing things.

A second, smaller surprise: **source-match can pass when the answer is wrong (q3).** A ✓ only means the right document was retrieved, not that the answer is correct.

