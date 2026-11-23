"""Literature values FOR COMPARISON ONLY.

Never use these as inputs, priors, starting values or tuning targets. Only the
plotting and reporting code may import this module; tests/test_infra.py fails if
any computational module does.

Slevin & Ohtsuki, PRL 82, 382 (1999): 3D Anderson model, box distribution, E = 0,
quasi-1D bars M = 4-14, transfer matrix + finite-size scaling.
"""
SLEVIN_OHTSUKI_1999 = {
    "W_c": 16.54,
    "Lambda_c": 0.576,
    "nu": 1.57,
    "nu_err": 0.02,
    "y": -2.8,  # approximate
}
