# Plan: can longer words push the model towards the general rule?

Status on 31 December 2026: **finished.** All 6 models are trained and the results are written up in the notebook. This file has what you need to continue from here without any earlier context.

## Background

The task: given a first word that sets the order of the letters, and a second word that is a random permutation of them, write the next permutation.

```text
> abcdef adbcfe adbecf.
```

"Larger" always means *later in the first word*, never later in the alphabet.

| Term | Meaning |
|---|---|
| **Step** | Going from one permutation to the next, for example `adbcfe -> adbecf` |
| **Ending** | The letters that change, for example `cfe -> ecf`. Only the order pattern counts, not the letters |
| **Size** | How many letters are in the ending |
| **Rank** | How many letters in the ending are smaller than its first letter |
| **Training round** | One update of the model. The code and logs also call this a "step" |

The rule: take the letter before the longest decreasing part at the end, swap in the next larger letter from that part, then sort the rest. Words of `n` letters have `n(n-1)/2` kinds of ending: 15 for 6 letters, 28 for 8.

### What came before

1. [`permutation_circuit.ipynb`](permutation_circuit.ipynb): a one-head model lists all 24 permutations of 4 letters by memorising positions.
2. [`next_permutation.ipynb`](next_permutation.ipynb): a 3-layer model writes the next permutation of 6 letters. It gets 98-99% on held-out steps, but 0% on the one new ending in each of 3 models. That is only 1 step per model, and those steps were rare in training, so the result was a hint and not a proof.

## The experiment

**Question:** if the model sees more kinds of ending, does it learn the general rule instead of separate cases?

Notebook: [`next_permutation_longer.ipynb`](next_permutation_longer.ipynb)

| | Mixed models | Control models |
|---|---|---|
| Word lengths | 6, 7 and 8 | 6 only |
| Seeds | 0, 1, 2 | 0, 1, 2 |

- Both use the same model (3 layers, 4 heads, width 128, about 615,000 parameters) and the same training: 8,000 rounds, batches of 512.
- Each seed holds out 4 whole endings, one each of size 4, 5, 6 and 7. They are removed at **every** length. The control can only be tested on the first 3, because it has no 7-letter words.
- 20% of the steps with familiar endings are held out too (rounded down, so the rarest endings have none).
- Within each length, every ending is shown equally often.
- Accuracy means the **whole word** is right, averaged over endings.

### How to read the result

| Accuracy on new endings | Meaning |
|---|---|
| Close to 100% | Good evidence for the general rule |
| Close to 0% | It learns separate cases |
| In between | It learned part of the rule. Section 7 of the notebook shows which part |

Only compare mixed and control on **6-letter words** (section 6 of the notebook). Their overall "new endings" numbers cover different words and are not comparable.

## Results

| Accuracy, whole word | Mixed 1 | Mixed 2 | Mixed 3 | Control 1 | Control 2 | Control 3 |
|---|---|---|---|---|---|---|
| Trained steps | 100% | 99.8% | 99.9% | 100% | 100% | 100% |
| New steps, familiar ending | 99.4% | 95.5% | 95.9% | 99.4% | 99.4% | 92.5% |
| New endings, all lengths trained on | 30.5% | 14.5% | 43.1% | 0% | 0% | 1.0% |
| New endings, 6-letter words only (fair comparison) | 17% | 0% | 22% | 0% | 0% | 1% |

Model 1 is seed 0, model 2 is seed 1 and model 3 is seed 2.

**Conclusion:** the models do not learn the full rule. Longer words helped 2 of the 3 models on the fair comparison, and did nothing for the third.

- On new endings, sorting the rest is right 90-96% of the time (controls: 38-68%), but the swap only 18-45%. The swap is the part that fails.
- New endings of 7 letters often work (54-100%). New endings of 4 letters never do (0-3%). We don't know why.
- The seeds differ in both random start and held-out endings, so the gap between models can't be explained by either one alone.

## Next experiment

**Let the model show its working.** Have it write the letter it will swap in before it writes the answer, and keep everything else the same: lengths, held-out endings, seeds and training. If the swap is the bottleneck, accuracy on new endings should go up. If the model still picks the wrong letter, the problem is the comparison itself, and a deeper model or more endings are the next things to try.

## Good to know

- `model_weights/` is ignored by git, so a fresh clone has no trained models and has to train all 6.
- A saved model is only reused if its settings match `cfg` exactly. Changing any value in `Config` means training again and **overwrites** the saved file. `LENGTHS` and `HELD_SIZES` are not part of that check, so delete the saved `next_permutation_lengths*` models if you change either one.
- The notebook checks that no held-out ending or step appears in training.
- The dependencies are `torch`, `numpy` and `matplotlib`.
- Allow about 7 minutes of training per model when nothing else uses the GPU (Apple M4). Running several at once saves almost no time.

## Other ideas

1. **More endings.** Words of up to 10 letters have 45 kinds.
2. **A deeper model,** to give it more room to compare letters.
3. **Separate the two causes.** Train several random starts with the same held-out endings.
4. **Look inside.** Which heads find a letter's place in the first word, and which ones compare places?
