# M5 step 1: MEVA as a source of concepts

**The question:** does MEVA hold a rare concept for M5, found from footage facts only? A state counts as rare if it is going on in 1–15% of a camera's time, on at least 3 days. **Verdict:** only activity-linked states can be seen this way, so M5 looks for a dataset chosen for its task ([M5 step 1](../../notes/milestones/M5.md#step-1-dataset-and-concept-current)); MEVA stays the fallback, and these rates serve the actions work later ([vlm_window_actions](../../notes/ideas/vlm_window_actions.md)).

## 1a · From MEVA's own annotations

**Source:** Kitware's evaluation-level annotations (all instances of the 37 activities marked), [meva-data-repo](https://gitlab.kitware.com/meva/meva-data-repo) at `421841a7`, pulled by [pull_meva.sh](../../scripts/pull_meva.sh). They cover 769 five-minute clips on 24 cameras, 80–235 minutes and 3–7 days per camera; all 769 are in the public bucket.

**Measure:** for each camera and activity, the share of annotated time when at least one instance is going on (the union of its spans). Texting and talking on the phone count as one state, "phone in use".

```
python3 -I dev/scripts/meva_rates.py workspace/media/meva/annotations/421841a75577b697c314e952e585aecbb1b99e17 \
    workspace/media/meva/bucket_drops-123-r13.txt --group phone=person_texts_on_phone,person_talks_on_phone
```

**Result:** cameras that pass rule 3, as share of time and days present.

| State, one frame (activity spans) | Kind | Cameras passing | One frame shows it? (agent's guess, 1b checks) |
|---|---|---|---|
| Holding a heavy object (`carries_heavy_object`) | modifier, or the object itself ("box") | 7: school.G330 10.8% 4 d · bus.G506 5.7% 3 d · hospital.G436 5.1% 3 d · school.G336 3.0% 3 d · hospital.G341 2.6% 3 d · school.G424 2.5% 3 d · school.G421 1.6% 3 d | Large object: yes, unless the person is tiny |
| Phone in use (`texts_on_phone` ∪ `talks_on_phone`) | modifier | 9: school.G336 14.6% 6 d · G420 8.7% 5 d · G638 8.6% 6 d · G339 7.5% 4 d · G424 4.1% 5 d · G300 3.4% 3 d · bus.G340 1.7% 3 d · school.G639 1.4% 5 d · G419 1.0% 4 d | Small object: only where people are near |
| Door opening (`opens_facility_door`) | an object COCO lacks (an open door) | 11, 1.0–3.8%, up to 6 days | A span is the moment of opening; a door can stay open longer |
| Reading a document | modifier | 2: school.G421 12.0% 5 d · G330 6.0% 3 d | Paper is small |
| Embracing | modifier, two people | 2, at most 1.6% | Yes, but thin |
| Handing over, hand contact, picking up | momentary | several | A moment of hands: ambiguous in one frame, dropped |
| Riding a bicycle | person and bicycle are both COCO | none (at most 3.3%, under 3 days) | — |

**What limits these numbers:**
- **The annotated clips are a chosen 11–42% of each camera's footage,** likely where the scripted activities happen, so rates in raw footage are probably lower. A pool built from annotated clips keeps its rates known: 2–4 h per camera.
- **Span time is not visible time.** A span says the activity is going on; the object may be hidden or the person tiny. 1b and the teacher check (step 2) measure what a frame shows.
- **Days are tight for carrying:** 3–4 days per camera, and pool and test need different days (D-13), so at most 2 pool days against 1–2 test days. Phone in use has 5–6 days on several cameras.
- **Phone in use is common in the gym:** school.G299 56%, G330 53%. Rarity is per camera, not per dataset.

**Agent's reading:** among activity-linked states, two stand out, holding a heavy object and phone in use, both on several cameras and sites. Door opening is a moment, not a state.

**What 1a can't see:** the annotations record activities, and objects only as person, vehicle, bag, bicycle and "other". So 1a can only find activity-linked states. Objects COCO lacks and physical modifiers (clothing, gear) are invisible to it, though they may well be the better concepts. These results are not a ranking of all candidates.
