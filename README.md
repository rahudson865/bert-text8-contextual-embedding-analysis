# BERT & Text8 — Contextual Embedding Analysis

**Author:** Reese (Reezy) Hudson  
**Tools:** Python, NumPy, Matplotlib, BERT, Hugging Face Transformers, Gensim, Word2Vec

## Project overview

This project investigates how different numerical text representations capture word meaning. A static word embedding assigns the same representation to a word regardless of its context, while a contextual model can produce different representations for the same word in different sentences. The analysis compares BERT's input embedding table, BERT's contextual hidden states, and a Word2Vec model trained on a subset of Text8.

The original experiment was completed as undergraduate Applied AI coursework at the University of Tennessee, Knoxville. This repository retains the recorded results and extends them with an offline numerical audit, clearer visualizations, and an optional live embedding probe.

## Data and models

- **BERT:** [google-bert/bert-base-cased](https://huggingface.co/google-bert/bert-base-cased), with a recorded input embedding matrix of 28,996 vocabulary entries by 768 dimensions.
- **Word2Vec:** A skip-gram model trained on the first 200 chunks of [Text8](https://github.com/piskvorky/gensim-data), approximately two million tokens. The original model had 8,270 vocabulary entries.
- **Controlled text examples:** Six sentences containing the word “bank” in its financial or geographic sense; two semantic-relation word pairs; and short occupation/control sentence templates.

| Original Word2Vec setting | Value |
|---|---:|
| Vector dimensions | 100 |
| Context window | 5 |
| Minimum word count | 20 |
| Workers | 1 |
| Seed | 123 |
| Epochs | 5 |
| Algorithm | Skip-gram |

The repository does not distribute Text8 or model weights. Full inference is optional, and the archived outputs can be examined without downloading BERT.

## Methodology

1. Inspect the static embedding matrix and train a Word2Vec baseline on Text8.
2. Extract contextual vectors from BERT's final hidden layer for specified words in controlled sentences.
3. Compare vectors using cosine similarity and cosine distance (1 minus similarity).
4. Compare the same word in two senses and examine a synonym/antonym pair across representations.
5. Probe differences in contextual similarity to the reference terms “woman” and “man” using matched sentence templates, then recenter each score relative to a comparison group.
6. Examine how the association results change when the comparison group is changed.

## Recorded results

### Contextual meaning: the word “bank”

The original notebook compared six sentences, three using the financial sense and three using the riverbank sense. The same static input-embedding row compared with itself has a cosine similarity of 1.000. The contextual representations instead change with sentence meaning.

![Recorded contextual similarity matrix for bank](figures/recorded_similarity_heatmap.png)

| Comparison | Cosine similarity |
|---|---:|
| Average within the same sense (six pairs) | 0.896 |
| Average across different senses (nine pairs) | 0.669 |
| Lowest cross-sense pair | 0.608 |

These averages were calculated from the three-decimal matrix saved in the original notebook. The observed separation illustrates sensitivity to context for this small example, not a validated word-sense-disambiguation system.

### Synonyms and antonyms

| Pair | BERT contextual distance | BERT static distance | Word2Vec distance |
|---|---:|---:|---:|
| good / great | 0.115 | 0.552 | 0.492 |
| good / bad | 0.127 | 0.520 | 0.355 |

In this controlled sentence, contextual BERT placed the synonym pair slightly closer than the antonym pair. The two static representations produced the opposite ordering. This illustrates the limitations of expecting distributional word similarity to capture lexical relationships perfectly, particularly with very small samples.

### Contextual association probe

The original experiment measured the cosine similarity difference between an occupation's contextual vector and the contextual vectors of “woman” and “man” in the same sentence template. Scores were centered relative to a comparison group. Positive values denote a greater relative similarity to the former reference term, and negative values denote a greater relative similarity to the latter.

The comparison used six occupation terms and four templates. It evaluated two control sets: other occupations, then unrelated objects. These are contextual associations in a model, not measures of demographic representation, abilities, suitability, or real-world characteristics of any group.

![Recentered contextual association scores with occupation controls](figures/recentered_occupational_controls.png)

![Recentered contextual association scores with object controls](figures/recentered_object_controls.png)

The results changed when the comparison set changed. For example, the occupation term “developer” fell inside the first comparison range but below the second range. A control range is descriptive: it is not a confidence interval or a statistically validated bias threshold.

The offline audit found a small numerical issue in the original object-control chart: a control word at the lower boundary was marked outside the range because rounded centered values were compared with a floating-point boundary. The new audit compares unrounded centered values with a small numerical tolerance. The two original charts and tables are preserved separately from the corrected review.

## Reproducible offline audit

The default workflow uses the recorded output tables. It does not download a language model, train Word2Vec, or generate new contextual inference results.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python audit.py
```

This generates a similarity heatmap, recentered association charts and tables, and an audit summary in `results/`.

Tests:

```bash
python -m unittest discover -s tests
```

## Optional live model evaluation

Install the optional requirements if you wish to recreate the embedding probes using actual model inference:

```bash
python -m pip install -r requirements-live.txt
python probe_live.py
python audit.py --records results/live_records --output results/live_audit
```

The live version downloads BERT and runs the controlled probes on CPU. It improves target-token extraction by using character offsets and averaging all target subword pieces rather than using only the first piece. New values may therefore differ from the archived classroom results.

To also reproduce the Text8 Word2Vec comparison:

```bash
python probe_live.py --word2vec
python audit.py --records results/live_records --output results/live_audit
```

The original notebook is also available for reference. The first association-probe attempt in its saved outputs was incomplete; the two later reruns were recorded and are the source of the archived association tables. The packaging workflow does not claim to have rerun those models.

## Applications and limitations

Contextual representations can be useful for semantic search, document processing, and tasks involving ambiguous language. These examples also show why model associations should be examined for sensitivity to evaluation choices before making fairness claims.

Important limitations include the small hand-selected sample, the choice of final-layer representations, the limited Text8 training subset, tokenizer behavior, and the effect of sentence phrasing. The object-control group produces less natural sentence contexts than occupational controls, so its different range cannot be treated as a more representative benchmark. No statistical significance testing, comprehensive demographic bias assessment, or causal evaluation was performed. This exploratory analysis is not appropriate for ranking people, employment screening, or other consequential decisions.

## Repository structure

- `notebooks/contextual_embeddings.ipynb` — original coursework and saved results
- `records/` — similarity matrix, word distances, and archived association experiments
- `figures/` — original and re-audited charts
- `audit.py` — offline numerical evaluation
- `probe_live.py` — optional BERT and Text8 inference/training workflow
- `docs/evaluation_protocol.md` — methodology and interpretation
- `tests/` — numerical, target-span, and control-boundary tests
- `requirements.txt` — offline dependencies
- `requirements-live.txt` — optional model dependencies

## References

- [BERT base cased model card](https://huggingface.co/google-bert/bert-base-cased)
- [Gensim data repository — Text8](https://github.com/piskvorky/gensim-data)
- Devlin et al. (2019). [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805).
- Zhao et al. (2018). [Gender Bias in Coreference Resolution](https://arxiv.org/abs/1804.06876).
- Bolukbasi et al. (2016). [Man is to Computer Programmer as Woman is to Homemaker? Debiasing Word Embeddings](https://arxiv.org/abs/1607.06520).

Original lab objectives, instructor attribution, and AI-assistance acknowledgments are retained in the notebook. An unnecessary corpus excerpt and stale progress output were omitted from the saved results.
