<div align="center">

<img src="docs/brand/banner.svg" alt="QueueWise — Contact-Center Queue Simulation & Capacity Intelligence" width="720">

</div>

# QueueWise — Contact-Center Queue Simulation & Capacity Intelligence

**Decide how many agents to schedule — then prove it holds up before the shift ships.** QueueWise forecasts hourly call volume, sizes the workforce with classic Erlang-C math, and then stress-tests that recommendation in a discrete-event simulator that models the one thing Erlang-C ignores: callers who hang up while waiting.

<div align="center">

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Tests: pytest](https://img.shields.io/badge/tests-pytest-0A9EDC.svg?logo=pytest&logoColor=white)](https://pytest.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://opensource.org/licenses/MIT)

</div>

> **Portfolio project.** Built to demonstrate queueing/simulation modelling and a clean forecast-to-validation pipeline on synthetic call data. Not hardened for production use.

---

## The problem

Staffing a contact center is a bet: forecast how many calls arrive each hour, then decide how many agents to put on the floor. The industry-standard answer is the **Erlang-C** formula — but Erlang-C assumes callers wait forever. Real callers don't. They abandon the queue when the wait gets long, which quietly changes both the service level you actually deliver and the number of agents you truly need.

QueueWise closes that gap. It runs the full loop — **forecast arrivals → size staffing with Erlang-C → validate the plan in a simulator that models abandonment** — so a schedule is checked against realistic caller behaviour before anyone commits to it.

## What it does

- **Forecasts** hourly call arrivals from historical patterns (weekly seasonality, trend, campaign spikes) with a LightGBM regressor.
- **Sizes staffing** with Erlang-C: the minimum agents to hit an 80/30 service level (80% of calls answered within 30s), plus a shrinkage uplift for breaks and absence.
- **Validates** that recommendation with a discrete-event simulation (DES) of an `M/M/c+G` queue — servers, a wait queue, and per-caller patience timers — reporting the service level and abandonment rate the plan would really produce.

## How it works

The three stages form one pipeline. The forecaster feeds the staffing model, and the simulator is the reality check on the analytic recommendation.

```mermaid
flowchart LR
    D["Synthetic call history<br/>(scripts/make_calls.py)"] --> F["LightGBM forecaster<br/>hour / day / week features"]
    F --> P["Hourly arrival forecast"]
    P --> E["Erlang-C staffing<br/>(models/staffing.py)"]
    E --> R["Agent recommendation<br/>+ shrinkage uplift"]
    R --> S["DES validation<br/>M/M/c+G with abandonment"]
    S --> O["Service level, abandon rate,<br/>worst-case replication"]
```

## The queueing math

### The Erlang-C gap

Given arrival rate $\lambda$, average handle time (AHT), $c$ agents and offered load $A = \lambda \cdot \text{AHT}$ (in Erlangs), Erlang-C gives the probability an arriving call has to wait:

$$P(\text{wait} > 0) = C(c, A) = \frac{\dfrac{A^c}{c!}\dfrac{c}{c - A}}{\displaystyle\sum_{k=0}^{c-1}\dfrac{A^k}{k!} + \dfrac{A^c}{c!}\dfrac{c}{c - A}}$$

From that, the service level — the fraction of calls answered within a target $T$ seconds — is:

$$\text{SL}(T) = 1 - C(c, A)\,e^{-(c - A)\,T / \text{AHT}}$$

`agents_required` walks $c$ upward until $\text{SL}(T)$ clears the target, then divides by $(1 - \text{shrinkage})$ to convert productive agents into scheduled headcount. This is the analytic recommendation — and it assumes infinite caller patience.

### `M/M/c+G` with abandonment

The simulator drops that assumption. Each caller carries a patience drawn from an exponential distribution; if their wait exceeds it, they abandon. The event loop races three event types:

- **Arrival** — if an agent is free, start service (handle time `~Exp(AHT)`); otherwise enqueue the caller and arm an abandonment timer.
- **Completion** — free the agent, then pull the next still-waiting caller from the queue.
- **Abandonment** — if the caller is still queued when their patience expires, remove them and count the abandonment.

Because abandonment removes load the analytic model never accounts for, the simulated service level and the Erlang-C estimate diverge — and that divergence is exactly what QueueWise surfaces. Results are averaged over several seeded replications (`simulate_replicated`) so the recommendation is judged on mean and worst-case behaviour, not a single lucky run.

## The simulation kernel

Alongside the pipeline's replication loop, `queuewise.kernel` is a standalone DES engine built around an **injected clock port** — the design showcase of the project. Time never comes from the wall clock; it comes from a pluggable `ClockPort`. A `VirtualClock` lets the kernel fast-forward from event to event in zero real seconds and replay bit-for-bit under a fixed seed, while a `SystemWallClock` adapter can pace the same simulation in real time. The engine, its clock ports and event queue are exercised directly by the kernel test suite.

```mermaid
classDiagram
    class ClockPort {
        <<interface>>
        +now() float
        +advance_to(target_time) None
        +reset(start_time) None
    }
    class VirtualClock {
        +now() float
        +advance_to(target_time) None
        +reset(start_time) None
    }
    class SystemWallClock {
        +now() float
        +advance_to(target_time) None
    }
    class SimulationKernel {
        +ClockPort clock
        +EventQueue event_queue
        +schedule(delay, event_type, payload) ScheduledEvent
        +step() bool
        +run_until(max_time) int
    }
    class CallCenterQueueSimulator {
        +SimulationKernel kernel
        +generate_poisson_arrivals()
        +run(duration) KernelSimulationResult
    }
    ClockPort <|-- VirtualClock
    ClockPort <|-- SystemWallClock
    SimulationKernel --> ClockPort : injects
    CallCenterQueueSimulator *-- SimulationKernel
```

Each `step()` pops the earliest event from a min-heap, advances the clock to that timestamp, dispatches the handler (which may schedule future events), and repeats until the horizon is reached.

## Getting started

```bash
make install                 # uv sync --group dev
uv run python scripts/make_calls.py   # generate synthetic call history -> data/processed/
uv run python -m queuewise.models.train   # train forecaster -> data/artifacts/forecaster.pkl

make api                     # FastAPI on http://localhost:8190
make ui                      # Streamlit dashboard on http://localhost:8691
```

The `/forecast-week` endpoint and the dashboard's staffing-plan tab need the trained `forecaster.pkl`, so run the data-generation and training steps first. `/staff` and `/simulate` work without it.

Or with Docker:

```bash
make docker-up               # api on :8190, ui on :8691
make docker-down
```

## API

Served by `queuewise.api.main:app`.

| Method | Route | Purpose |
|---|---|---|
| `GET`  | `/health` | Liveness check |
| `GET`  | `/staff?rate=<calls/hr>` | Erlang-C recommendation for an arrival rate, with a simulated cross-check |
| `POST` | `/simulate` | Simulate a given `arrival_rate_per_hour` + `n_agents` and return service level / abandon rate |
| `GET`  | `/forecast-week` | Next-week hourly arrival forecast and per-hour scheduled agents (requires the trained forecaster) |

## Programmatic use

The injected-clock kernel can be driven directly for deterministic, replayable runs:

```python
from queuewise.kernel import CallCenterQueueSimulator, VirtualClock

sim = CallCenterQueueSimulator(
    n_agents=12,
    mean_service_seconds=180.0,
    mean_patience_seconds=120.0,
    target_answer_seconds=20.0,
    clock=VirtualClock(),
    seed=42,
)
sim.generate_poisson_arrivals(arrival_rate_per_hour=180.0, duration_seconds=3600.0)
result = sim.run(duration_seconds=3600.0)
print(result.as_dict())
```

`as_dict()` returns `offered`, `answered`, `abandoned`, `within_target`, `service_level`, `abandon_rate`, `avg_wait_seconds`, `max_wait_seconds` and `agent_occupancy`. The exact values depend on the seed and inputs — run it to produce numbers for your configuration.

## Evaluation

Everything runs on **synthetic** data, so there's a known generating process to measure against.

- **Forecaster** — `queuewise.models.train` reports busy-hour MAPE against a naive weekly-profile baseline (same hour-of-day / day-of-week average) and logs both to MLflow, so you can see the lift the model adds over the trivial baseline. Reproduce:

  ```bash
  uv run python -m queuewise.models.train
  make mlflow                 # inspect runs at http://localhost:5020
  ```

- **Staffing vs. reality** — the test suite checks the properties that matter rather than headline numbers: Erlang-C monotonicity, that `agents_required` actually hits its target service level, that simulated service level improves (and abandonment falls) as agents are added, and that with near-infinite patience the DES converges to the Erlang-C prediction.

Numbers are intentionally not quoted here — they depend on the generated dataset and seed. Run the commands above to produce them for your configuration.

## Testing

```bash
make test                    # uv run pytest --cov
```

- `tests/test_queue.py` — Erlang-C math, forecaster quality, DES behaviour, API contract
- `tests/test_simulation_kernel.py` — virtual clock, event-queue ordering, and deterministic kernel runs

## Limitations

- All data is synthetic; the forecaster and staffing thresholds would need recalibration on real call-detail records.
- The queueing model assumes exponential handle times and exponential patience (`M/M/c+G`); real handle-time and patience distributions are often heavier-tailed.
- Erlang-C and the DES treat each hour independently — no warm-up carryover, skill-based routing, or multi-skill queues.
- The API's `/staff` and `/simulate` routes use the replicated event-loop simulator (`simulation/des.py`); the injected-clock kernel is exposed programmatically, not wired into the HTTP layer.

## Project structure

```
src/queuewise/
├── kernel/       # Injected-clock DES engine: ClockPort, EventQueue, CallCenterQueueSimulator
├── simulation/   # Replicated M/M/c+G event loop used by the API (des.py)
├── models/       # Erlang-C staffing math + LightGBM arrival forecaster + training
├── api/          # FastAPI app (main:app) and routes
├── ui/           # Streamlit dashboard (staffing plan + what-if simulator)
└── settings.py   # Config loading (configs/config.yaml)
scripts/          # make_calls.py — synthetic call-history generator
```

## License

MIT

---

<div align="center">

**Jackson Marcus** · Senior AI & Machine Learning Engineer

[![GitHub](https://img.shields.io/badge/GitHub-jackson--marcus-181717?logo=github&logoColor=white)](https://github.com/jackson-marcus)
[![Email](https://img.shields.io/badge/Email-contact-D14836?logo=gmail&logoColor=white)](mailto:wajahatanees41@gmail.com)

</div>
