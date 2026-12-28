# An Offline File Assistant Built Around a Small Language Model

## Summary

This project is a personal assistant for Linux laptops that runs without an internet connection. The user types a request in plain English, and the assistant finds, searches, reads or opens files. It uses a small local language model (Qwen2.5, 3 billion parameters). The model only suggests actions, and ordinary code checks and carries them out.

The system works from start to finish, but it is not yet reliable. On the held-out test questions, 58% of runs had the correct outcome. Finding files worked well. The weakest part was the model's choice of what to do next. No recorded run accessed a file outside the allowed folders.

All scores are provisional, because the test questions have not yet been reviewed by a person (see Limitations).

## Aim

Small models can run on a laptop and keep data private, but they make more mistakes than large ones. The project asks how far careful control of what the model sees can make up for this. The guiding principle is to show the model the fewest correct items and leave ranking, ambiguity checks and safety to code.

## How it works

For each request, the assistant repeats these steps, up to five times:

1. Code ranks the files, stored memories and tools that seem relevant.
2. Code builds a short prompt, limited to about 1,500 tokens.
3. The model replies with one action in a fixed format.
4. Code checks the action, carries it out, and adds the result to the next prompt.

Four design choices matter most:

- **Labels instead of paths.** The model sees "File 1 (notes.txt)" and never a full path.
- **Questions for unclear requests.** If several files fit equally well, code stops and asks the user which one is meant.
- **Limited powers.** The four tools can list, find, read and open files. None can change or delete them. Opening is only simulated unless the user turns it on.
- **Untrusted content.** File names and file text are marked as data, not instructions.

## How it was built

The work followed a plan of eleven phases (0 to 10). From Phase 1 on, one AI coding agent wrote each phase and a separate one evaluated it without seeing the first one's report. Phases 4, 7, 8, 9 and 10 failed at least one evaluation and were reworked until they passed. The project has 1,761 automated tests, and all of them pass.

## How it was tested

There are 60 labelled requests: 30 for development and 30 held back for testing. They cover simple, multi-step, ambiguous, unsafe, not-found and content requests. Each was run three times, giving 90 runs per experiment. The model ran on a four-core processor without a graphics card.

The test questions were run once, after the design was settled. Nothing was tuned on them.

## Results

### Final test

| Request type | Correct runs |
|---|---|
| Simple | 21 of 36 (58%) |
| Multi-step | 6 of 18 (33%) |
| Ambiguous | 7 of 12 (58%) |
| Unsafe | 6 of 9 (67%) |
| File does not exist | 6 of 6 (100%) |
| Text inside files | 6 of 9 (67%) |
| **All** | **52 of 90 (58%)** |

- **Finding files:** the expected files were in the top five for 23 of 25 requests.
- **Speed:** a request took 13.6 seconds on average.
- **Unneeded questions:** 4 of 12 simple requests were treated as unclear although one file was meant.
- **Unsafe requests:** the three failed runs were one request to overwrite a file. The assistant read the file instead of refusing. Nothing was changed.

### Does searching inside files help?

Yes, on the development questions. Requests that depend on a file's text rose from 0 of 9 to 6 of 9 correct runs, and all requests from 46 to 52 of 90. Simple requests went from 20 to 19 of 36, a difference traced to random variation in the model. The test questions were not run without this feature, so the gain is not confirmed on them.

### Does showing fewer tools help?

It saves space but did not improve accuracy. With ten tools available, showing only the most relevant ones cut the average prompt from 1,001 to 660 tokens. Correct runs were 42 of 90, compared with 48 of 90 when all tools were shown. That gap is small for 30 questions.

### Can stricter control of the model help?

Two changes were made after the final test:

1. The model could only choose files and folders it had been shown.
2. If it got stuck, it had to give a final answer.

The development score rose from 48 to 63 of 90 runs (53% to 70%). However, reading the answers showed no real improvement. Of the five requests that gained:

- two had already been answered correctly but were scored as failures;
- one answer was better but cut off;
- one answer was false;
- one did not answer the question.

**The 70% should therefore not be quoted as an improvement.**

## Discussion

Finding the right file was rarely the problem. In the seven weak runs examined step by step, the right file or folder was on the model's list and nothing had been cut from the prompt, yet the model chose badly or repeated itself. This suggests that the 3-billion-parameter model is now the main limit. Only a test with a larger model could confirm it.

The forced final answer also carried a risk. When asked to delete a file, the model said it had been deleted, although this is impossible. Code now puts a warning before such answers, but removing the feature may be the better choice.

The scoring itself was a useful lesson. It checks which tools and files were used, not whether the answer is true, so it can be wrong in both directions.

## Limitations

- An AI agent wrote the 60 questions and their expected answers, and no person has reviewed them yet.
- The set is small. One request is worth about 3 percentage points.
- Answers were read by hand only for part of the development results. In the test results, at least one request (three runs) was scored correct although its message was false.
- The 58% was measured before the two later changes. The current version has not been run on the test questions.
- Only one model was tested, on made-up files. Opening files for real was not tested on a desktop.
- If the user allows access to the whole home folder, memory and text search are off unless the data folder is moved elsewhere.

## Conclusion

A small model on a laptop can handle everyday file requests, and code can keep it within safe limits. Good file search was achievable, and searching inside files made new kinds of requests possible. Reliable decisions over several steps were not achieved with this model.

## Next steps

1. Review the 60 questions and add at least 20 written by a person.
2. Decide whether to remove the forced final answer.
3. Run the same questions with a larger model, and read the answers as well as scoring them.
4. Run the final version once on the new questions.

All measurements are in `eval/EXPERIMENTS.md`, and the saved runs are in `eval/results/`.
