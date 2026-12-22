# Evaluation protocol and interpretation

**Author:** Reese (Reezy) Hudson

## Representations
The original experiment compares the static input lookup table of BERT base cased, the last-layer contextual outputs of BERT, and a skip-gram Word2Vec model using the first 200 chunks of Text8. The classroom Word2Vec configuration was 100 dimensions, window 5, minimum frequency 20, single worker, seed 123, and five epochs.

## Evaluation
The word “bank” is used in six sentences, split into financial and geographic senses. Pairwise cosine similarity is evaluated for all pairs; the offline audit calculates within-sense and across-sense means from the saved rounded matrix. “Good/great” and “good/bad” provide small illustrative lexical-relation comparisons measured by cosine distance.

The association probe uses occupation terms, two gender reference words, and four shared sentence templates. The difference between two cosine similarities is averaged over the templates, then centered on the mean for the chosen comparison group. The centered minimum and maximum of the comparison group define a descriptive range. This is not a statistically established fairness boundary.

## Correction and reproducibility
The original object-control table records one control at the range boundary as below the range. The re-audit recalculates centered values from the saved means before display rounding and uses a tiny tolerance for numerical comparisons. All controls should fall within their own range by construction. This correction is explicitly separate from the archived notebook results.

The optional live workflow locates target character spans and averages all corresponding subword representations. It uses the model in evaluation mode. Text8 Word2Vec training is opt-in; missing words are reported as absent rather than represented by zero vectors. New model outputs can differ because of code changes, dependencies, and checkpoint revisions.

## Limitations
Only a very small set of sentences, occupations, reference words, and controls was examined. Control selection and grammatical plausibility affect the observed associations. Model representations do not prove traits, preferences, abilities, or stereotypes to be true. No downstream fairness evaluation, statistical significance, or causal analysis was performed. The offline numerical audit was tested; full model inference and Word2Vec retraining were not rerun during repository packaging.
