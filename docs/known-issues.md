# Known issues

Open issues that can affect you when you use the project. None of them changes a published
result.

| Id | What | What to do |
| --- | --- | --- |
| G1 | **An instruction in a column description can still steer v2's auditor** when it is written as a plain fact or addressed to "the reviewing model". v2.strip removes orders and requests: on the first set of injection cases, obeyed went from 66 of 105 to 0 of 105; on a second set written afterwards, from 9 to 7 of 105. v1's agent reads the same descriptions and wasn't measured. | Write descriptions yourself, as plain facts about the column. The 20 benchmark datasets are fixed and sealed, so the published results aren't affected. |
| P19 | **On a Mac, the API's container and a run on the host can't see each other's run lock**, because Docker Desktop's file sharing doesn't enforce file locks. | Don't start a run on the host while the API's container is running one. |
| P4 | **A full disk during a model call is recorded as the model's failure.** The first time, the run runs again; the second time, it counts as the system's failure. | Keep a few GB free before long runs. |
| — | **Whether a column is a leak depends on when you predict.** On the benchmark, v2's rules dropped bank-marketing's call duration and sick's T3, which a realistic model may not have; on Pima diabetes they dropped `plas`, a false alarm. | Check the dropped columns in `data-report`, and judge them by when your prediction is made ([results](results.md#what-the-three-dropped-columns-are)). |
| — | **bank-marketing's rows are ordered by date,** from May 2008 to November 2010, so `data-add`'s warning on `V11` is right in substance, though it comes from month names. As is common in benchmarks built on OpenML, this project splits it at random, so absolute scores on it may be optimistic. The comparison stays fair: every system uses the same split. | Read bank-marketing's scores as a comparison between systems, not as what a model would score on later calls. |
| — | **Classification only,** with a random stratified split. | For data ordered in time, a random split can leak; `data-add` warns about date columns. |
| — | **Windows** runs only through WSL 2, untested; native Windows isn't supported (the run lock uses Unix file locks). | Use Linux, macOS, or WSL 2. |

## Not built

- **Long-term memory** of past runs. It would change what the agent does, so it would be a new
  version with its own measurement.
- **Live tracing** through OpenTelemetry. Each run's trace is written in OpenTelemetry's format
  after the fact ([trace-view.md](trace-view.md)), and a run's progress streams through the API.
