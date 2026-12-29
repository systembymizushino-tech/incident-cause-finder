# Questions and answers

Study notes written by Claude. Cover the answers and try each question first.

**1. Why is the loudest service often not the cause?**
Trouble travels upwards. If `ledger` is slow, `payments` waits for it, `orders` waits for `payments`, and `gateway` waits for
everyone. The gateway shows the most pain although it is healthy.

**2. What is a trace, and what is a span?**
A trace is the story of one visit through all services. A span is one step in it, with a start, an end and a parent. The trace
id travels in a request header, so spans from different processes can be joined.

**3. What is "own time"?**
The length of a service's span minus the time it spent waiting for its own calls. Calls that run at the same time are
counted once. A service that only waits for others has little own time, so it is not blamed.

**4. How can a trace show a crashed service, if it records nothing?**
Its callers record lost connections, and the number of its own spans drops to zero. Silence is evidence too.

**5. Why is a wrong timeout setting so hard to find?**
The broken service gives up on its calls too early. The services it calls finish their work and look fine, but the caller's
spans say "timeout". A simple reading blames the service that was called. The real cause is the impatient caller.

**6. Why test on kinds of fault that were not in training?**
Real incidents are often new. Testing on familiar kinds only shows that the model remembers patterns. Boosting scored 99% on
familiar faults and 64% on new ones. The first number alone would have been misleading.

**7. Why did boosting fall so far?**
It cuts features at exact values it saw in training. A crash creates lost connections. If no training example had any, no tree
ever looks at that feature. The networks combine all features smoothly, so an unusual value still has some effect.
This is a likely explanation; I did not test it separately.

**8. Why did the graph network not win?**
The features already compare each service with its callers and its calls, so most of the graph's information is there. The extra
connections give the network more ways to learn patterns that only fit the familiar faults.
This, too, is an explanation and not a proven fact.

**9. Why repeat the test with three random starts?**
A network starts from random numbers, so results differ. One run gave 90% and another 79%. Reporting only the best would be
dishonest. The average, 86%, is the fair number.

**10. Why should the model be able to say "not sure"?**
A wrong answer sends an engineer to the wrong place during an emergency. When the first two suspects are close, the
model says so. On new kinds of fault it was right 93% of the time when sure, and 68% when not.

## Exercises to do yourself

- Add a ninth fault to `lab.py`, such as a service that sometimes answers twice as slowly for one kind of visit. Does the model find it?
- Change `rule_own` so that it finds wrong timeouts. Can a better rule beat the network?
- Add a tenth service, record new incidents, and see whether the old model still works.
