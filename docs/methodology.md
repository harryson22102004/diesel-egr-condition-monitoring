# Methodology and assumptions

## Signal model

The demo generator creates run-grouped operating trajectories. Engine speed and load vary over a run; coolant temperature, exhaust temperature, boost and intake pressure respond to operating conditions. Fault states perturb a subset of signals to create testable diagnostic pathways. This is a didactic synthetic simulator, not a validated thermodynamic model.

## Feature engineering

Features include EGR command tracking error, boost-to-intake pressure relationships, exhaust-to-coolant thermal margin, EGR-flow-per-load and emission-per-load ratios. Rolling means and standard deviations are shifted by one sample before calculation, so a feature at time t does not use future observations.

## Validation

Unique run identifiers are split before estimator fitting, stratified by run-level fault label. No run can be present in both train and test sets. The supervised model predicts fault type. A separate Isolation Forest is fitted only on healthy training rows and evaluated as an anomaly flag on held-out runs.

## Interpretation

Random Forest impurity importance is not treated as causal evidence. Extend the project with permutation importance, SHAP, calibration and operating-condition-specific error analysis before using explanations in engineering decisions.

## Safety

This software is for education and research. It is not a certified engine monitoring, emissions compliance, control or safety system. Do not connect it to an operating engine or use its alerts to make maintenance decisions without engineering validation.
