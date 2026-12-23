# <Name> (`<name>-v0`, `<name>-twin-v0`)

*One sentence: what is controlled, and why it is hard.*

| | |
|---|---|
| Control interval, episode length | |
| Observation, action dimension | |
| Differentiable | yes / no, and why |
| Validation level | see below |

## Task

Who decides what, how often, and what a good episode is.

## Action

| Name | Range | Unit | Meaning |
|---|---|---|---|

## Observation

| Name | Unit | Sampling, delay, noise | Meaning |
|---|---|---|---|

Hidden from the policy: ...

## Reward and constraints

| Term | Weight | Unit | Source of the weight |
|---|---|---|---|

Constraints in `info["violations"]`: ...

## Physics

States, equations and what drives them.

## Validation card

| Compared with | Quantity | Error | Tolerance set beforehand | Result file |
|---|---|---|---|---|

Validation level: **V0** runs; **V1** conservation laws and limiting cases; **V2** agrees with an independent program or measured
data within a tolerance set beforehand.

Not validated: ...

## Plant and twin

| What differs | Plant | Twin | Source |
|---|---|---|---|

## Baselines

Give the tuning procedure and seeds, a local comparison command and an official reproduction command if available.

## Known limitations

## Sources and licences
