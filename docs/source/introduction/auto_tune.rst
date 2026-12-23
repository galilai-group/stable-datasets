Loader tuning (moved)
=====================

Cost models and loader auto-tuning depended on the old ``PlanLoader`` engine. They now live in
`stable-pretraining <https://github.com/sami-bg/stable-SSL>`_. This package still exposes storage layouts and the
decode registry that a tuner measures.