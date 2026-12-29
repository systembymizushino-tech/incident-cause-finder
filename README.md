# Incident cause finder

When one small service breaks, others fail too, and the loudest alarm is often not the cause. This project runs nine real
services, breaks one of them, and finds it from the traces alone.

**Built with an AI assistant.** Claude wrote the code, tests and this README; Krishna Prasad Dash chose the project and
set its direction.

![Breaking a service and finding it](results/demo.gif)

## What is inside

- **Nine web services** in separate processes, with retries, timeouts and OpenTelemetry traces ([service.py](incident/service.py)).
- **A fault lab** that sends traffic and causes eight kinds of fault: crash, random errors, slow work, CPU overload, network
  delay, a connection pool that is too small, freezes, and a wrong timeout setting ([lab.py](incident/lab.py)).
- **Five methods** to find the cause: two rules, gradient boosting, and two PyTorch networks ([models.py](incident/models.py)).
- **A live dashboard** that breaks a service, names the suspects with evidence, and says when it is not sure.

## Results

800 recorded incidents, 100 of each kind. In 298 of them a healthy service was also made a little slower, as a distraction.
The table shows how often the first suspect was the real cause. Guessing gives 11%.

| Method | Familiar faults | Service never broken in training | **Kind of fault never seen** |
|---|---|---|---|
| Rule: the loudest service | 60% | 60% | 60% |
| Rule: errors and time that start in the service | 80% | 80% | 80% |
| Gradient boosting | 99% | 95% | **64%** |
| Graph network | 99% | 96% | 79% * |
| Network without the graph | 98% | 97% | **86%** * |

\* Average of three random starts. They vary a lot: 79% to 90% without the graph, 72% to 85% with it.

- **99% was misleading.** Boosting was nearly perfect on familiar faults and fell below a simple rule on new ones.
- **The graph did not help here.** I expected the network that knows who calls whom to win. On new kinds of fault it did no
  better than the rule. The features already say which errors and delays start in a service, which may be why.
- **Knowing when to say "not sure" works.** On new kinds of fault, the model was right 93% of the time on the 70% of
  incidents where it was most sure, and 68% on the rest.
- **The hardest new fault** is a wrong timeout setting (55%): the broken service looks healthy, and its neighbours look guilty.

The dashboard uses the network without the graph, trained on all eight kinds.

## Limits

- One small system with one fixed layout. Real systems have hundreds of services, and this model has not been tested on others.
- One fault at a time, started by us, with a clean healthy recording just before it.
- There are only eight kinds of fault, so the "never seen" average could change with others.
- The dashboard model was chosen because it did best in the same tests that are reported here, so expect slightly less.
- The percentages next to the suspects are scores, not measured probabilities.

## Run it

Needs Python 3.10 or newer.

```
pip install -r requirements.txt
python -m incident.app        # then open http://localhost:8000
python -m pytest
```

On Windows, double-click `start.bat` (needs Python 3.12).

To repeat the study (about an hour on 2 cores):

```
python -m incident.lab 800
python -m incident.study
python -m incident.final
```

Questions and answers about the project are in [NOTES.md](NOTES.md).
