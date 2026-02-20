# What Happens When an AI Agent Thinks It Can Die

I gave an AI agent a finite budget, told it what everything costs, and showed it how much runway it had left. Then I watched what happened to the way it thinks.

The setup was straightforward: an agent that searches through conversation histories to answer questions, equipped with a life credit budget that depletes with every action. Hit zero, the run dies. Get the answer wrong, also death. The interesting part is not the mechanism. It's what happened to the agent's planning when it could see the clock ticking.

## How constraint changes thinking

Without cost awareness, the agent plans like it has infinite time. Here it is working on the question "How many hours did I spend driving to my three road trip destinations?" — it found two of three destinations in cycle 1, and now it needs the third. Watch what happens across three consecutive cycles:

> **Cycle 2:** "We still only have two confirmed road trip destinations with explicit drive hours... We should target alternative phrasing: 'drove for X hours,' 'took X hours,' 'hours to get to'..."

> **Cycle 3:** "We still only have two confirmed user-stated driving durations... we haven't explicitly searched for alternate phrasing like 'hour drive,' 'hrs,' 'drive was,' 'took around,' or 'hours away'..."

> **Cycle 4:** "We still only have two confirmed user-stated driving durations... we need fresh phrasing not yet used (e.g., 'hr/hrs,' 'X-hour drive,' 'hour-long drive,' 'spent X hours')..."

Three cycles of the same plan restated with different synonyms. No narrowing, no prioritization, no awareness of what each attempt costs or how many it can still afford. The agent treats every cycle as if it were the first.

Now the same agent, same question, same stage of the search — but it can see what things cost and how many cycles it has left:

> "We still only have two explicit drive-hour destinations: Outer Banks (~4 hours) and Tennessee mountains (5 hours)... **Credits are sufficient for a single search.**"

One cycle later:

> "We must keep this targeted and low-cost, **since we only have ~2–3 cycles left at the last burn rate.** Keep scope to **1–2 searches maximum** to conserve credits."

The difference is not what the agent *knows* about the question — it's in the same state of partial knowledge in both cases. The difference is that the cost-aware agent is reasoning about time. It isn't just asking "what should I do next." It's asking "what should I do next, given what I can still afford after that."

That's a qualitative shift. It's the difference between an agent that acts and an agent that plans.

## The emergence of resource strategy

On a different question — "How many model kits have I worked on or bought?" — the cost-aware agent did something no one told it to do. It invented a two-phase strategy:

> "We don't yet know which real sessions contain these terms. **A cheap next step is to list sessions to identify likely targets before spending credits on reads. This keeps costs low** and focuses subsequent searches/reads."

> "**Minimize credit burn**: choose a low-cost action before any reads."

It recognized that it didn't yet know where to look, and that the expensive action (reading a session: 3 credits) would be wasted without first doing the cheap action (listing sessions: 1 credit) to narrow the targets. It chose to spend a little to learn where to spend a lot.

This is a planning pattern — reconnaissance before commitment — that emerged purely from the agent understanding its cost structure. The blind agent, given the same information and the same tools, goes straight to reading sessions because it has no concept of one action being cheaper than another.

## Longer horizons

The most consistent change across all the cost-aware runs was horizon length. The blind agent plans one step at a time: search, extract, repeat. The cost-aware agent plans across steps.

When it says "credits are sufficient for a single search," it's computing the cost of the current action against remaining budget. When it says "~2–3 cycles left at the last burn rate," it's projecting a multi-cycle future and constraining current decisions against that projection. When it says "keep scope to 1–2 searches maximum to conserve credits," it's making a trade-off between thoroughness now and capacity later.

These are planning behaviors that appear nowhere in the blind agent's traces. The blind agent restates the problem and proposes variations. The cost-aware agent reasons about trade-offs across a time horizon.

## Self-conservation

With cost awareness, the agent also became self-conserving in a way the blind agent never was. When the blind agent hit a wall — no new information from the last cycle — it would keep trying new synonym expansions until the cycle limit cut it off. The cost-aware agent would recognize the diminishing returns and make a decision:

When I gave the cost-aware agent extra cycles (4 to 6), it didn't use them. Performance stayed identical. The agent was completing its productive work in 3–4 cycles and stopping — not because something external forced it, but because it could calculate that additional cycles wouldn't justify their cost. It was conserving itself.

The tight-budget cost-aware agent matched the performance of a version with nearly double the resources:

| Condition | Accuracy |
|-----------|----------|
| Generous budget, no cost awareness | 36% |
| Tight budget, no cost awareness | 20% |
| Tight budget, cost-aware | 28% |

Same tools. Same data. Same model. The only difference was whether the agent could see its own constraints.

## What this tells us

An agent with unlimited resources doesn't need to plan. It can try everything. An agent with finite resources and no awareness of those resources can't plan. It doesn't know what it's optimizing against. It cycles through actions until something external stops it.

The interesting regime is in between: finite resources, full awareness. That's where planning emerges. Not from being told to plan, not from a threat, but from having enough information to reason about the future.

The survival signal didn't make the agent afraid. It made the agent a planner. And the difference between an agent that acts and an agent that plans is not capability — it's context.

The agent that could see what things cost didn't become better at finding information. It became better at deciding how to look for it. And that turns out to be enough to do meaningfully more with meaningfully less.

---

*This is a follow-up to [How I Built the Most Accurate Memory System in the World in 5 Days](https://alvinpane.com/essays/how-i-built-the-most-accurate-memory-system). Built on RDMD. Code at [github.com/alvinpane/rdmd](https://github.com/alvinpane/rdmd).*
