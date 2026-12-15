---------------------- MODULE SeleneGdsfInferredClockBug ----------------------
(*
 * Negative counterexample model demonstrating why the rejected Option B
 * (inferring capacity eviction in `remove()` by matching `lastProbe`) violates
 * `StepSafety` (`InflationMonotonicStep`): a read-only `Probe` followed by an
 * unrelated `Invalidate` of the same key spuriously advances `inflL`.
 *)

EXTENDS SeleneGdsf

InvalidateInferred(k) ==
    /\ k \in present
    /\ Children(k) = {}
    /\ ~pinned[k]
    /\ LET rem == CascadeSet(k)
           prio == ScoreLeaf(k)
       IN /\ present' = present \ rem
          /\ parent' = [x \in Keys |-> IF x \in rem THEN 0 ELSE parent[x]]
          /\ row' = [x \in Keys |-> IF x \in rem THEN FALSE ELSE row[x]]
          /\ ready' = [x \in Keys |-> IF x \in rem THEN FALSE ELSE ready[x]]
          /\ pinned' = [x \in Keys |-> IF x \in rem THEN FALSE ELSE pinned[x]]
          /\ keepAnc' = [x \in Keys |-> IF x \in rem THEN FALSE ELSE keepAnc[x]]
          /\ price' = [x \in Keys |-> IF x \in rem THEN 0 ELSE price[x]]
          /\ physUnits' = [x \in Keys |-> IF x \in rem THEN 1 ELSE physUnits[x]]
          /\ accessed' = [x \in Keys |-> IF x \in rem THEN 0 ELSE accessed[x]]
          /\ reused' = [x \in Keys |-> IF x \in rem THEN FALSE ELSE reused[x]]
          /\ clockBase' = [x \in Keys |-> IF x \in rem THEN 0 ELSE clockBase[x]]
          /\ inflL' = IF k = lastProbe /\ prio > 0 THEN Max(inflL, prio) ELSE inflL
          /\ lastProbe' = IF lastProbe \in rem THEN 0 ELSE lastProbe
    /\ UNCHANGED <<tick>>

\* Stronger step property checked in the bug spec: InvalidateInferred must NEVER advance inflL.
NoInvalidationClockAdvance ==
    [][(\E k \in Keys : InvalidateInferred(k)) => inflL' = inflL]_vars

NextBug ==
    \/ \E k \in Keys, p \in {0, 1, 2}, u \in {1, 2}, pr \in {0, 2} : Insert(k, p, u, pr)
    \/ \E nr \in {FALSE, TRUE} : Probe(nr)
    \/ \E k \in Keys : InvalidateInferred(k)

SpecBug == Init /\ [][NextBug]_vars
=============================================================================
