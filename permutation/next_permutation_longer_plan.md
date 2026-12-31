# Plan: can longer words push the model towards the general rule?

Status on 31 December 2026: **training in progress, write-up not started.** This file has what you need to finish the experiment without any earlier context.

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

## Results so far

| Model | Rounds done | Trained steps | New steps, familiar ending | New endings |
|---|---|---|---|---|
| Mixed, seed 0 | 8,000 (finished) | 100% | 99.2% | 27.7% |
| Control, seed 0 | 8,000 (finished) | 100% | 99.4% | 0% |
| Mixed, seed 1 | 8,000 (finished) | 99.5% | 95.5% | 13.2% |
| Control, seed 1 | 8,000 (finished) | 100% | 100% | 0% |
| Mixed, seed 2 | in progress | | | |
| Control, seed 2 | in progress | | | |

Whole-word accuracy of the finished mixed model (seed 0) on the endings it never saw:

| New ending | 6 letters | 7 letters | 8 letters |
|---|---|---|---|
| `adcb -> bacd` | 4% | 1% | 0% |
| `cedba -> dabce` | 43% | 27% | 28% |
| `efdcba -> fabcde` | 0% | 38% | 4% |
| `cgfedba -> dabcefg` | - | 99% | 92% |

The control gets 0% on the three 6-letter cases, where the mixed model averages about 16%.

**Working conclusion, to be checked in detail for seeds 1 and 2:** longer words help a little, but the model does not learn the full rule. For seed 0, copying the unchanged letters is almost always right and sorting the rest is 83-100% right. The swap is what fails, from 0% to 99% depending on the ending.

## What is left

1. **Train the remaining models.** Run the notebook from top to bottom inside `permutation/`. It loads any model it finds in `model_weights/` and trains the missing ones. Allow about 7 minutes per model when nothing else uses the GPU (Apple M4). Running several at once saves almost no time.
2. **Check the pattern.** Do all 3 mixed models beat their control on 6-letter words? Is the swap the weak part each time? Do any endings succeed for all lengths, like `cgfedba` did?
3. **Write the text.** Replace each `TODO` in the notebook, using the results of all 6 models:
   - `TRAIN`: overall accuracy, mixed and control
   - `GRID`: which endings work and which fail
   - `CONTROL`: whether longer words helped, on 6-letter words
   - `PARTS`: which part of the rule fails, and which wrong letter gets swapped in
   - `END`: the conclusion
4. **Clean up.** Remove the "work in progress" note, look at both figures (`figures/longer_1_accuracy.png` and `figures/longer_2_endings.png`), and save the notebook with its outputs.

Style: match the two earlier notebooks. Plain words, short sentences, "What do we see?" after each result, and clear limits on what the results show.

## Good to know

- `model_weights/` is ignored by git, so a fresh clone has no trained models and has to train all 6.
- A saved model is only reused if its settings match `cfg` exactly. Changing any value in `Config` means training again and **overwrites** the saved file. `LENGTHS` and `HELD_SIZES` are not part of that check, so delete the saved `next_permutation_lengths*` models if you change either one.
- The notebook checks that no held-out ending or step appears in training.
- The dependencies are `torch`, `numpy` and `matplotlib`.
- The whole notebook has been run once with very short training to check that every cell works. It has not yet been run with fully trained models.

## Ideas for after this

1. **Show the working.** Let the model write the letter it will swap in before it writes the answer. This targets the part that fails, so try it first.
2. **More endings.** Words of up to 10 letters have 45 kinds.
3. **A deeper model,** to give it more room to compare letters.
4. **Look inside.** Which heads find a letter's place in the first word, and which ones compare places?
