# SonicPulse Model Evaluation

## Overall test performance

- Test recordings: 400
- Number of classes: 50
- Accuracy: 0.8375
- Macro precision: 0.8501
- Macro recall: 0.8375
- Macro F1-score: 0.8317
- Weighted F1-score: 0.8317

## Best-performing classes

- dog: F1 = 1.0000
- crow: F1 = 1.0000
- hen: F1 = 1.0000
- snoring: F1 = 1.0000
- church_bells: F1 = 1.0000

## Classes requiring improvement

- airplane: F1 = 0.3077
- helicopter: F1 = 0.5000
- door_wood_creaks: F1 = 0.5714
- water_drops: F1 = 0.5882
- can_opening: F1 = 0.6154

## Evaluation notes

- Results come from the held-out ESC-50 test fold.
- The test set was not used for gradient updates.
- Per-class results are available in per_class_metrics.csv.
- See the confusion matrix for class-level errors.

These results measure performance on ESC-50 and do not
establish real-world emergency alarm detection reliability.