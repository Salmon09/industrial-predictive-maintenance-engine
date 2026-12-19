# Maintenance Policy and Work-Order Priorities

## Priority rules
- URGENT: predicted RUL of 15 cycles or fewer, or anomaly index above 0.9 together with RUL below 30. Ground the engine and remove it within 24 hours.
- HIGH: predicted RUL between 16 and 30 cycles (CRITICAL band). Schedule a shop visit within 5 days and inspect immediately.
- MEDIUM: predicted RUL between 31 and 70 cycles (WARNING band), or anomaly index above 0.8. Plan an inspection at the next scheduled check.
- LOW: healthy engines with a single drifting sensor. Add to the watch list and keep trending.

## Work-order contents
Every work order must state the engine ID, priority, the action to take, and the reason, including the predicted RUL and the sensors that are drifting.

## Planning guidance
- Do not schedule more than 3 engine removals in the same week; stagger HIGH work orders by RUL.
- Order long-lead spare parts (HPC and HPT blade sets) when an engine enters the WARNING band, not when it becomes CRITICAL.
- Re-run the prediction after any maintenance action to confirm that the health has recovered.

## About the predictions
RUL is predicted by an ensemble of an LSTM, a Transformer encoder and an XGBoost model trained on run-to-failure data. The test RMSE is about 13 cycles, so treat predictions as a range of roughly plus or minus 13 cycles and plan conservatively.
