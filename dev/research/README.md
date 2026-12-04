# Research

Write-ups of experiments: one Markdown file per question (e.g. "does curated selection beat random?", the holy grail proof in M5).

Each write-up holds:
- **the question** and what would count as an answer;
- **the setup**, as run ids from `workspace/store/`, so every number can be traced back to the runs that made it;
- **the results**: small tables and plots exported from the store (CSV, PNG), kept next to the write-up;
- **the verdict**, honest, including "it didn't work, and here is what we try next".

Raw runs, weights and frame caches stay in `workspace/` (heavy, gitignored). Only the conclusions and the small files that support them live here, in git.

## Write-ups

| Write-up | Question |
|---|---|
| [m2_filters_dedupe](m2_filters_dedupe/README.md) | What do cheap filters and DINOv3 de-duplication leave of the pool? |
| [m3_sam3_test_day](m3_sam3_test_day/README.md) | What does SAM3 find on the test footage, and what does it cost? |
| [m3_checked_test_set](m3_checked_test_set/README.md) | What did a person change to make the test set true, and how reliable is it? |
| [m3_pilot](m3_pilot/README.md) | How good is SAM3 against a person's own blind boxes? |
| [m4_training_labels](m4_training_labels/README.md) | Which of SAM3's boxes should train the student? |
| [m4_selection](m4_selection/README.md) | What do the three selection methods pick from the pool? |
| [m4_first_curve](m4_first_curve/README.md) | Does a student learn from SAM3's unchecked labels, and does it improve with more frames? |
| [m5_candidates](m5_candidates/README.md) | Does MEVA hold a rare concept for M5, found from footage facts only? |
| [m5_datasets](m5_datasets/README.md) | Which public dataset has long fixed-camera video with a concept stock YOLO lacks? |
| [m5_stock_teacher](m5_stock_teacher/README.md) | Is stock yolo26s weak on forklifts, and is SAM3 good enough to teach them? |
| [m5_pool](m5_pool/README.md) | Do sample, DINOv3, dedupe and SAM3 give a usable pool and val on Smart Spaces? |
| [m5_recipe](m5_recipe/README.md) | Does the student recipe train every budget fully, from 25 frames to 500? |
| [m5_curve](m5_curve/README.md) | Does selecting frames beat random on forklifts, per checked frame (D-17)? |
| [m6_transporter_test](m6_transporter_test/README.md) | A person-checked test set for the Transporter on W015 |
| [m6_stock_teacher](m6_stock_teacher/README.md) | Is stock blind to the Transporter, and can SAM3 teach it, with which prompt? |
| [m6_shortlist](m6_shortlist/README.md) | Can a ranking from frame vectors spare SAM3 most of the pool before it runs? |
| [m6_curve](m6_curve/README.md) | On the Transporter: how much is training luck, does selecting from SAM3's labels still win, do varied objects or rarity change it, and does reviewing the teacher's boxes by group fix rarity? |
| [m6_ppe_teacher](m6_ppe_teacher/README.md) | Which teacher tells per person box whether they wear a vest or a hard hat: SAM3 with a rule, a concept head on box vectors, or a VLM? |
| [m6_hat_test](m6_hat_test/README.md) | The hard-hat test on W020: is stock's person box a poor hard-hat detector, and does SAM3 with a rule teach it? |
| [m6_hat_curve](m6_hat_curve/README.md) | The hard-hat curve: students close stock's gap; selection wins at equal frames but ties random's 500 at 250 (D-17 fails), the concept being on 83% of frames |
