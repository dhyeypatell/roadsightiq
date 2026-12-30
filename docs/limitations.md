# Limitations

- RoadSightIQ is offline research software. It is not a driver-assistance or safety system.
- **Current state:** a fine-tuned detector was tested once on held-out images, and a local API and
  web interface serve it. It also tracks objects in short recorded clips. Distances are estimated only
  for approved research recordings, never for uploads.
- **Track IDs are not a count of real objects.** On 19 test drives IDF1 was 0.601, with 192 ID switches among
  611 labeled objects. An ID can be lost, swapped or given to a second object.
- **People are tracked poorly:** only 19% of their labeled boxes were found and tracked (vehicles: 66%). Many
  are detected with too little confidence to start a track, and are then shown without an ID.
- Tracking was measured on a tall 1550 x 2048 picture, which is shrunk more than a normal wide video.
- **The report describes model output, not the road.** Errors of the detector and tracker appear in it. "First
  reported" is not when an object arrived, and picture thirds are not lanes.
- **Review candidates are not confirmed errors.** On development drives, 79% of the low-confidence candidates
  were wrong, against 56% of all reported objects. The short-track rule did no better than chance, and there
  were too few broken tracks to judge that rule. Objects that no model reported are never listed.
- Reviews and results are lost when a clip expires or the server stops. Export what should be kept.
- **The research replay is unreliable.** On 24 test drives it found 8 of 14 events and reported 7 false ones. With
  so few events the 95% intervals are wide: 20 to 86% found, 21 to 80% correct.
- **Its distances assume a flat road and a known camera position.** They fail on slopes and for objects that do
  not stand on the road. Over 60 m away, three of four objects get no distance, and the rest are about 32% off.
- Its events ignore turns, lanes and right of way. They are not collision predictions, and no event does not mean
  that nothing was near.
- **One object can get two boxes** with different classes, such as `bus` and `truck`.
- Clips are analyzed at up to 5 frames per second. Anything between the analyzed frames is not seen.
- **The API is for one local user.** It has no login, rate limit or time limit on a single image. Do not
  expose it to a network.
- **The best model still misses 39% of labeled objects** at confidence 0.25, including 55% of small ones and
  about half of the pedestrians. See `docs/model-card.md`.
- Scores come from a class-boosted subset with 2018 labels. They do not predict full-dataset results.
- The smoke test runs a COCO-pretrained model on one sample photo and one drawing. It shows that
  inference works on this machine and says nothing about accuracy.
- **Observed false positives:** on the synthetic drawing, which contains no traffic light, the pretrained
  model reported three `traffic_light` detections with confidence of at least 0.25.
- Boxes assume that the browser and the API turn a photo the same way. If the picture's shape differs, the
  boxes are hidden; a picture that is only upside down in one of them would not be noticed.
- Only seven classes are supported. No detections does not mean the road is clear.
- Confidence scores are model outputs, not calibrated probabilities.
- For uploads, boxes give image position only, not distance, speed or collision risk.
