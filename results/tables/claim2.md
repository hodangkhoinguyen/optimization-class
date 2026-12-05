Adversarial target tau' <= g* (exact LP g* minus 1e-6 rel. for mnist; best-found value for deep nets);
every 'futile' verdict is therefore a false futility.

| problems | dtype | concavity guard | certificate | checks | false futility |
|---|---|---|---|---|---|
| deep | float64 | NO guard | bundle | 160 | 0 |
| deep | float64 | NO guard | region_cut | 2600 | 0 |
| deep | float64 | NO guard | single_cut | 8000 | 0 |
| mnist | float32 | guard | bundle | 1600 | 0 |
| mnist | float32 | guard | region_cut | 40500 | 0 |
| mnist | float32 | guard | single_cut | 80000 | 0 |
| mnist | float64 | guard | bundle | 1600 | 0 |
| mnist | float64 | guard | region_cut | 40500 | 0 |
| mnist | float64 | guard | single_cut | 80000 | 0 |
