# Lift Lab · A/B test analyzer

**Did version B really win, or did you get lucky?** Lift Lab answers that in plain English. It shows the lift, a range
you can trust, the chance each version is best, whether your traffic split is broken, what happened to revenue, and how
long your next test needs to run.

**▶ Try it:** https://lift-lab-five.vercel.app/app/  ·  **Overview:** https://lift-lab-five.vercel.app

It runs entirely in your browser (Python compiled to WebAssembly via [stlite](https://github.com/whitphx/stlite)), so
nothing you upload ever leaves your machine. The first visit downloads Python and takes a few seconds.

<p align="center">
  <a href="docs/media/demo.mp4"><img src="docs/media/demo.gif" alt="Lift Lab in use" width="760"></a><br>
  <a href="docs/media/demo.mp4"><b>▶ Watch the full demo video</b></a>
</p>

![Verdict: B beats A with a +17.9% lift](docs/screens/verdict-light.jpg)

<table>
  <tr>
    <td width="50%"><img src="docs/screens/revenue-light.jpg" alt="Revenue per visitor and average order value"><br><sub><b>Revenue</b>: more orders isn't always more money</sub></td>
    <td width="50%"><img src="docs/screens/plan-light.jpg" alt="Sample size planner with a power curve"><br><sub><b>Plan a test</b>: visitors and days needed, before you start</sub></td>
  </tr>
  <tr>
    <td><img src="docs/screens/peeking-dark.jpg" alt="Peeking lab simulation, dark mode"><br><sub><b>Peeking lab</b> (dark mode): why checking daily creates fake winners</sub></td>
    <td><img src="docs/screens/data-light.jpg" alt="Data summary, downloads and upload format"><br><sub><b>Data</b>: summary, CSV downloads and the upload format</sub></td>
  </tr>
</table>

## What it does
| Tab | What you get |
|---|---|
| **Verdict** | Winner / loser / keep going / no clear winner, in plain English. Lift with its range, "per 10,000 visitors", chance each version is best (Bayesian), a traffic-split (SRM) check, and a lift chart |
| **Revenue** | Revenue per visitor and average order value with Welch's t-test, so a conversion win that loses money gets caught |
| **Plan a test** | Visitors per variant and days needed for a lift you care about, with a power curve and a quick-reference table |
| **Peeking lab** | Simulates thousands of A/A tests in the browser to show how daily peeking inflates false winners (5% becomes about 28%) |
| **Data** | Summary table, results and sample CSV downloads, the upload format |

Input: the built-in sample test, numbers typed in by hand, or a CSV with one row per visitor (`variant`, `converted`,
optional `revenue`; common aliases like `group`/`purchased`/`amount` work). Up to 3 variants.

## The statistics (and why)
| Question | Method | Why this one |
|---|---|---|
| Is the difference real? | Two-sided z-test, **unpooled** standard error | The same error drives the test and the range, so "significant" and "range excludes 0" can never disagree |
| Lift range | **Fieller's interval**, found by inverting that same test | Never contradicts the verdict, and stays calibrated for big lifts. A delta-method log-ratio interval was rejected because it can disagree with the test; "difference ÷ control rate" was rejected because it covered only 88.7% at a 50% lift |
| Two challengers | Bonferroni (p × 2, range at 97.5%) | Simple, and keeps p-values and ranges consistent |
| Small samples | No winner/loser until every arm has **10+ conversions and 10+ non-conversions** | The normal approximation is unreliable below that (0/100 vs 4/100 gives p = 0.04 but proves nothing) |
| Which is best? | Beta(1,1) posteriors, 200k seeded Monte Carlo draws | Gives "chance of being best" that marketers actually ask for |
| Broken traffic split | Chi-square goodness of fit, alarm at p < 0.001 | The industry-standard sample-ratio-mismatch check; it overrides every other verdict |
| Revenue | Welch's t-test | No equal-variance assumption; revenue is skewed and mostly zeros |
| Sample size | n = (z₁₋α/₂ + z₁₋β)² (p₁q₁ + p₂q₂) / Δ² | Matches the test the app runs, so planned power is the power you get |

No SciPy at runtime (it would slow the browser version down), so the distribution functions are hand-written and checked
against SciPy to within 1e-9.

## How it was validated
- **97 automated tests** (`python -m pytest -q`), including exact checks against SciPy and hand-worked textbook
  examples, edge cases (0% and 100% conversion, tiny samples, uneven splits, bad uploads), and **Monte Carlo
  calibration**:

  | Check (10,000 simulated tests each) | Target | Result |
  |---|---|---|
  | False winners when there's no real difference | ≤ 5% | 4.5% |
  | True lift inside the 95% range | 95% | 95.0% |
  | Power at the planned sample size | 80% | 79.9% |
  | Relative range vs significance call, random uneven splits | 0 disagreements | 0 of 20,000 |
  | Daily peeking false winners (28-day A/A test) | (demo) | 28.1% vs 5.2% looking once |

- **Independent statistical review**: an adversarial review found real issues (the original log-ratio range could
  contradict the verdict, winners could be declared from 0 vs 4 conversions, a crash on tiny revenue samples). All were
  fixed with regression tests, and a second review graded the statistics *sound and consistent*.
- **End-to-end browser tests** with Playwright: every tab, downloads, seven upload scenarios, confidence-level changes,
  manual entry, mobile in light and dark mode, no console errors.

## Run it locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project structure
| Path | Purpose |
|---|---|
| `stats_engine.py` | All statistics (pure Python + NumPy) |
| `insights.py` | Turns results into the plain-English verdict |
| `data.py` | Sample experiment and CSV parsing |
| `app.py`, `ui.py`, `.streamlit/config.toml` | Streamlit app, design system, light/dark theme |
| `tests/` | Exact, edge-case, calibration, verdict and web-sync tests |
| `docs/index.html` | Scroll-animated overview page |
| `docs/app/` | In-browser build of the app (stlite); refresh with `python scripts/build_web.py` |
| `scripts/screenshots.py` | Regenerates the screenshots with Playwright |

## Limitations
- Fixed-horizon tests only: no sequential testing, so plan the sample size and don't stop early (the Peeking lab shows why).
- Average order value only looks at buyers; if a variant changes *who* buys, treat it as a clue, not proof. Revenue per visitor is the fair comparison.
- The sample test is synthetic.
