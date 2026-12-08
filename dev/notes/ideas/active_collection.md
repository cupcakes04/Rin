# Active collection: a body that goes and looks

> Status: **raw.** Serves S2, S1. From [the 2026-12-07 brainstorm](../brainstorms/processed_2026-12-07.md). Not before the FYP's thesis is in (D-60).

Without a body, collection is passive: Rin chooses among frames a camera happened to record. With one (a robot, real or simulated), it becomes active: the robot can go where the model is unsure (a new angle, bad light, the object it keeps missing) and record more there.

```mermaid
flowchart LR
    L["On-the-spot mode (D-59)<br/>VLM + SAM3 live"] -->|"everything it sees"| P[("Store: candidate pool")]
    P --> R["Rin loop: select,<br/>check, distil"] --> SP["Specialist on the edge"]
    SP -->|"unsure here:<br/>a request, not a command"| ROB["Robot project:<br/>decides whether and how to go"]
    ROB -->|"new footage,<br/>camera + time"| P
```

- **The boundary (D-60):** Rin says where it is unsure; the robot project owns the motion and decides whether to go. Rin never drives.
- **Simulation (Gazebo, ROS 2) tests the policy:** where to drive, when to stop and look, whether the loop improves the model, safely and repeatably, with labels free. Not perfect: a simulator boxes objects even where they are hidden, as Smart Spaces did in M5 (D-42), so its labels get the same visibility rule. **Real footage tests the perception:** rendered images aren't real footage, and M5–M6 showed synthetic results only partly carry over (D-54).
- **The first body:** the user's FYP robot (D-60), in its Gazebo world and later as the personal hardware build.

**Where it breaks:**
- Collection with no check teaches the teacher's errors (D-49): the judge ladder and a person's spot checks stay in the loop.
- **Unsure is 2D; going there is 3D.** Rin says where it is unsure in one camera's image (D-60). Turning that into a place to drive to needs the camera's pose and depth, and is the robot project's to work out; the request has to carry enough (camera, time, box) for it to.
- A model collects what it detects and never what it misses: frames where nothing was found are sampled on purpose, as the quiet frames are in M7 (D-41).

**Trigger:** the FYP's thesis is submitted (31 Mar 2027) and S2's live mode exists.
