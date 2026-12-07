# Remediation: decision engine

Status: development, not accepted.

## Round 1 — baseline review

The original local explorer returns a fixed top five, has a single fixed ranking preference, displays only point summaries, and does not support a budget or meaningful comparison. Its old validation checks a narrow set of paths. Screenshots are ephemeral workflow artifacts. The retained predictive models do not establish prospective company-specific accuracy.

## Round 2 — evidence engine

Separate historical comparison from prediction. Use one cohort-wide company profile and a shared set of complete contributing companies per initiative. Report weighted quartiles, effective sample size, downside frequency, budget fit and Pareto status. Preserve relative ranks when a budget removes initiatives. Compare weighted and unweighted medians in a bounded retrospective held-company diagnostic before treating similarity weighting as useful.

Remaining: integrate the engine in a polished workflow, evaluate usability and accessibility, test package execution and failure handling, retain permanent safe example screenshots, and revisit documentation and final score only after verified results. Raw company data must not be redistributed by the new work.

## Round 3 — comparison workspace

The workspace is an actual Flask route with server-side pagination, search and sorting, preference/budget inputs and a two- or three-initiative comparison. The initial [verified run](https://github.com/LeonardLeo/ClimateAction-Insights-SMB/actions/runs/47838136989) passed 21 automated tests and both browser scripts. The full data diagnostic covered eight large cohorts and 938 matched historical company-initiative outcomes. The weighted comparator originally used a different quantile convention from its unweighted comparator; the next round aligns both conventions and reruns the test.

### Permanent intermediate screenshots (invented demo records)

![Initial ranked workspace](review/iteration-01/desktop.jpg)

[Initial comparison](review/iteration-01/comparison.jpg) · [Initial mobile layout](review/iteration-01/mobile.jpg)

The screenshots are retained as engineering review evidence, not final marketing images. Review identified duplicate results in the comparison view, an unnecessarily tall mobile profile and inconsistent GBP formatting. This round removes the repeated results panel, makes mobile profile editing collapsible and supports comparing initiatives across all result pages. The revised implementation still requires fresh validation.


## Round 4 — corrected comparator and expanded use cases

The corrected [workflow](https://github.com/LeonardLeo/ClimateAction-Insights-SMB/actions/runs/47841222622) passed 22 tests, demo and original-data browser scenarios, and a fresh launch from the extracted application ZIP. The audit covered 24 cohorts and 120 held companies, reporting 2,437 matched outcomes. The comparison now includes graphic quartile ranges and percentile-rank explanations, with a focused mobile metric view added in the next commit. No new raw company data has been published.
