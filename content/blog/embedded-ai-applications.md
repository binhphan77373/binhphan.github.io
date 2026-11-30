# Evaluating Embedded AI in Five Vision Applications

Embedded vision applications share a capture and inference pipeline. Their outputs serve different decisions, so their acceptance tests should measure different kinds of error. A detector can score well on individual frames while a tracker repeatedly changes identity or a gesture interface fires twice for one movement.

## Object detection and tracking

A detector predicts classes and bounding boxes per frame. A tracker associates detections over time. Keep frame IDs and timestamps so you can see when missed or stale detections affect tracking. Evaluate the detector with a localization and classification metric such as average precision, then evaluate association with a tracking metric such as HOTA. Measure identity failures around occlusion and when the detector runs less often than the camera. [HOTA](https://arxiv.org/abs/2009.07736). [Letterboxing and box coordinates](../opencv/).

## Face recognition and verification

In one-to-one verification, the model compares an image with the reference for a claimed identity. Test an authorized workflow with enrollment and test captures under varied lighting and pose. Pick a threshold on validation and report the false match rate for different-identity pairs and the false non-match rate for same-identity pairs. Keep identities separated across development and test when claiming generalization to new people. Document how reference embeddings are stored and how an incorrect decision can be reviewed. [NIST FRTE 1:1 verification](https://pages.nist.gov/frvt/html/frvt11.html). [Auditing bias](../ethics-bias/).

One-to-many recognition searches a gallery. A probe from someone outside the gallery can still produce a false identification. Measure that event on non-enrolled probes and record the gallery size and test population. The resulting rate answers a different question from the pairwise false match rate above. [NIST FRTE 1:N identification](https://pages.nist.gov/frvt/html/frvt1N.html).

## Gesture recognition

Use a sequence of frame-level scores or a short clip model. A single high score may come from a transient pose. One simple trigger waits for two consecutive scores above a threshold before emitting an event. At 20 Hz, the second qualifying sample adds 50 ms after the first. Add a rule for when the detector can rearm and use a held-out sequence to count missed gestures, duplicate events, false triggers, and time from onset to recognition. [Pooling and timing across video frames](../multimodal/).

## Autonomous navigation for robots and drones

In a simulator or a recorded replay, evaluate perception timestamps alongside estimates from other sensors. An object may have moved by the time a prediction reaches the planner. Include slow frames, occlusions, and stale inputs in the replay, and verify that the simulated system handles those cases as designed. Measure time from capture to usable output, availability of fresh estimates, and behavior when the model cannot supply a result. [End-to-end deadlines](../embedded-real-time/). [Camera timestamps](../vision-sensors/).

## Medical imaging on embedded devices

For a research workflow such as checking image quality, verify how the device reads image geometry, orientation, and intensity values. Medical imaging formats can carry metadata beyond the pixel array. Keep every image from a patient in a single split when estimating performance on unseen patients. Report performance by device and acquisition conditions with the labeled sample counts. Evaluate the on-device pipeline against a reference workflow and measure the effect of calibration and compression on errors. [DICOM standard overview](https://dicom.nema.org/medical/dicom/2025a/output/html/part01.html). [Grouped evaluation splits](../data-preparation/).

## Compare outcomes as well as model scores

Define an output contract and a test for a failure the user would notice. For example, track switches belong in the tracking report, duplicate triggers belong in the gesture report, and stale frames belong in a navigation replay. Measure those outcomes with camera capture and other application tasks running. [Measuring edge pipeline performance](../edge-deep-learning/).
