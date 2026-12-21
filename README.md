# Mind Scan

Watch a small AI think, then remove parts of its brain and see what it forgets.

![Mind Scan](screenshot.png)

I trained a 5.5 million parameter transformer from scratch to do math. Mind Scan runs the real model in a web page and draws all 7,168 of its neurons in 3D while it answers. [Watch the 29 second demo](demo.mp4).

## Try it

Download this repo and open `index.html` in Chrome. There is nothing to install, and it works offline.

1. Click **Think**. It solves `3x+5=20`.
2. Click **Remove the top equation head**.
3. It answers the same question again, and gets it wrong.

You can click any large dot to remove that attention head. The AI retakes a 220 question exam each time.

## What happened when parts were removed

200 questions per skill. An answer only counts if every character is right.

| Removed | Result |
|---|---|
| Nothing | 100% on eight skills. Divide 66%, log base b 70%, b^x = n 68% |
| Layer 4, head 7 | Solve for x: 100% to 36%. Add, subtract and multiply stay at 100%. The three weakest skills lose 13 to 16 points |
| 5 neurons out of 7,168 | Divide: 66% to 33%. Removing 5 random neurons: 63% to 66% |
| Layer 1, head 1 | Almost everything falls to about 0%. Solve for x falls to 19% |

All the numbers are in [results/verify.txt](results/verify.txt), from `tools/verify.py`, which was written separately from the code that found these parts.

**Be careful what you conclude.** Removing a part shows that the model needs it, not that the skill lives only there. The 5 neurons were found by searching for ones that division relies on. The test questions come from the same generator as the training questions, so some may have been seen in training.

## How to read the picture

- A thought starts at the bottom and rises through 7 layers.
- The character beside each layer is what the AI would answer if it stopped there.
- Flashes and connecting lines come from the real model. Dots are placed and colored by the skill that relies on them most.

## Files

- `index.html`: the finished page, with the model inside
- `src/`: the page, the drawing code and the JavaScript model runner
- `model/`: the trained weights (int8), the model code and the question maker
- `tools/study.py`: the experiments. `tools/verify.py`: the separate check
- `tools/build.py --page`: rebuilds `index.html` after you change `src/`

The Python tools need `pip install -r requirements.txt`.

## Related

[esp32-math-llm](https://github.com/alankrup540-rgb/esp32-math-llm): an earlier, smaller version of this model running on an ESP32-S3 chip, answering questions on a phone. It also has the training code.

## Credits

I trained the model. Mind Scan was built with Claude. MIT license.
