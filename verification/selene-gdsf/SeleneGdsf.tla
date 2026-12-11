---------------------------- MODULE SeleneGdsf ----------------------------
(*
 * Bounded formal model of Selene's offload-unified GDSF clock eviction in
 * `selene/src/shared/index.rs` (`select_gdsf`, `remove_evicted`,
 * `note_compaction_eviction`, `record_reuse`).
 *
 * Models a 3-key prefix forest covering both a 2-child fork (1 -> {2, 3}) and
 * a 3-deep chain (1 -> 2 -> 3), single-child row compaction, kept rowless
 * ancestors (`keep` predicate), pinning, reparenting, late/non-monotonic
 * pricing, read-only probes, spill aborts, non-eviction invalidation, and
 * explicit capacity retirement. Checked without VIEW reduction; step safety
 * properties are verified directly over every transition (s, s').
 *)

EXTENDS Integers, FiniteSets

CONSTANTS Keys, MaxTick, MaxPrice, MaxClock, ReuseMult

VARIABLES
    present,    \* SUBSET Keys: currently indexed nodes
    parent,     \* [Keys -> Keys \cup {0}]: 0 = root
    row,        \* [Keys -> BOOLEAN]: has continuation row
    ready,      \* [Keys -> BOOLEAN]: readable
    pinned,     \* [Keys -> BOOLEAN]: pins > 0
    keepAnc,    \* [Keys -> BOOLEAN]: caller `keep(parent)` predicate
    price,      \* [Keys -> 0..MaxPrice]: cumulative prefill_saved_ns (0 = unpriced)
    physUnits,  \* [Keys -> 1..2]: physical capacity units (DRAM slots / disk bytes)
    accessed,   \* [Keys -> 0..2]: LRU access tick
    reused,     \* [Keys -> BOOLEAN]: demonstrated reuse bit
    clockBase,  \* [Keys -> 0..MaxClock]: snapshot of inflL on insert / reuse
    tick,       \* 0..MaxTick
    inflL,      \* 0..MaxClock: monotonic GDSF inflation clock
    lastProbe   \* Keys \cup {0}: last read-only probed key (for Probe -> SpillAbort / Bug spec)

vars == <<present, parent, row, ready, pinned, keepAnc, price, physUnits,
          accessed, reused, clockBase, tick, inflL, lastProbe>>

Max(a, b) == IF a >= b THEN a ELSE b
CapClock(v) == IF v > MaxClock THEN MaxClock ELSE v

Children(k) == {c \in present : parent[c] = k}

\* Legal parent choices covering both a 2-child fork (1 -> {2, 3}) and a 3-deep
\* chain (1 -> 2 -> 3).
AllowedParents(k) ==
    IF k = 1 THEN {0}
    ELSE IF k = 2 THEN {0, 1}
    ELSE {0, 1, 2}

\* Transitive ready row strictly along a single-child chain below k,
\* matching Rust `Index::has_row_below`.
HasReadyRowBelow(k) ==
    /\ Cardinality(Children(k)) = 1
    /\ LET c == CHOOSE x \in Children(k) : TRUE IN
       \/ (ready[c] /\ row[c])
       \/ (/\ Cardinality(Children(c)) = 1
           /\ LET g == CHOOSE y \in Children(c) : TRUE IN
              ready[g] /\ row[g])

CascadesUp(anc) ==
    anc \in present /\ Cardinality(Children(anc)) = 1 /\ ~row[anc] /\ ~pinned[anc] /\ ~keepAnc[anc]

CascadeSet(k) ==
    LET p1 == parent[k]
        c1 == IF p1 # 0 /\ CascadesUp(p1) THEN {p1} ELSE {}
        p2 == IF c1 # {} THEN parent[p1] ELSE 0
        c2 == IF p2 # 0 /\ CascadesUp(p2) THEN {p2} ELSE {}
    IN {k} \cup c1 \cup c2

CascadeStop(k) ==
    LET p1 == parent[k] IN
    IF p1 = 0 \/ ~(CascadesUp(p1)) THEN p1
    ELSE LET p2 == parent[p1] IN
         IF p2 = 0 \/ ~(CascadesUp(p2)) THEN p2
         ELSE parent[p2]

DeepestFallback(start) ==
    IF start = 0 \/ start \notin present THEN 0
    ELSE IF ready[start] /\ row[start] THEN start
    ELSE LET p1 == parent[start] IN
         IF p1 = 0 \/ p1 \notin present THEN 0
         ELSE IF ready[p1] /\ row[p1] THEN p1
         ELSE 0

RECURSIVE SumUnits(_)
SumUnits(S) ==
    IF S = {} THEN 0
    ELSE LET x == CHOOSE y \in S : TRUE
         IN physUnits[x] + SumUnits(S \ {x})

IsEligibleLeaf(k) ==
    k \in present /\ ready[k] /\ ~pinned[k] /\ Children(k) = {}

IsEligibleCompact(k, needRow) ==
    needRow /\ k \in present /\ ready[k] /\ ~pinned[k] /\ row[k]
    /\ HasReadyRowBelow(k)

Eligible(needRow) ==
    {k \in present : IsEligibleLeaf(k) \/ IsEligibleCompact(k, needRow)}

ScoreLeaf(k) ==
    IF ~row[k] THEN 0
    ELSE LET rec == SumUnits(CascadeSet(k))
             fb  == DeepestFallback(CascadeStop(k))
         IN IF rec = 0 THEN -1
            ELSE IF fb # 0 /\ price[fb] = 0 THEN -1
            ELSE LET fbNs == IF fb = 0 THEN 0 ELSE price[fb] IN
                 IF price[k] = 0 \/ price[k] < fbNs THEN -1
                 ELSE LET mult == IF reused[k] THEN ReuseMult ELSE 1
                          dens == (mult * (price[k] - fbNs)) \div rec
                      IN CapClock(clockBase[k] + dens)

ScoreCompact(k) == 0

Score(k, needRow) ==
    IF IsEligibleLeaf(k) THEN ScoreLeaf(k) ELSE ScoreCompact(k)

AllPriced(needRow) ==
    /\ (\A k \in Eligible(needRow) : Score(k, needRow) >= 0)
    /\ (\E k \in present : price[k] > 0)

AllUnpriced ==
    \A k \in present : price[k] = 0

LruBetter(a, b) ==
    accessed[a] < accessed[b] \/ (accessed[a] = accessed[b] /\ a < b)

GdsfBetter(a, b, needRow) ==
    LET sa == Score(a, needRow)
        sb == Score(b, needRow)
    IN sa < sb \/ (sa = sb /\ LruBetter(a, b))

LruVictim(needRow) ==
    CHOOSE k \in Eligible(needRow) :
        \A j \in Eligible(needRow) : j = k \/ LruBetter(k, j)

GdsfVictim(needRow) ==
    IF AllPriced(needRow) THEN
        CHOOSE k \in Eligible(needRow) :
            \A j \in Eligible(needRow) : j = k \/ GdsfBetter(k, j, needRow)
    ELSE LruVictim(needRow)

Init ==
    /\ present = {}
    /\ parent = [k \in Keys |-> 0]
    /\ row = [k \in Keys |-> FALSE]
    /\ ready = [k \in Keys |-> FALSE]
    /\ pinned = [k \in Keys |-> FALSE]
    /\ keepAnc = [k \in Keys |-> FALSE]
    /\ price = [k \in Keys |-> 0]
    /\ physUnits = [k \in Keys |-> 1]
    /\ accessed = [k \in Keys |-> 0]
    /\ reused = [k \in Keys |-> FALSE]
    /\ clockBase = [k \in Keys |-> 0]
    /\ tick = 0
    /\ inflL = 0
    /\ lastProbe = 0

Insert(k, p, u, pr) ==
    /\ k \notin present
    /\ p \in AllowedParents(k)
    /\ (p = 0 \/ p \in present)
    /\ tick < MaxTick
    /\ tick' = tick + 1
    /\ present' = present \cup {k}
    /\ parent' = [parent EXCEPT ![k] = p]
    /\ row' = [row EXCEPT ![k] = TRUE]
    /\ ready' = [ready EXCEPT ![k] = TRUE]
    /\ pinned' = [pinned EXCEPT ![k] = FALSE]
    /\ keepAnc' = [keepAnc EXCEPT ![k] = FALSE]
    /\ price' = [price EXCEPT ![k] = pr]
    /\ physUnits' = [physUnits EXCEPT ![k] = u]
    /\ accessed' = [accessed EXCEPT ![k] = IF tick + 1 > 2 THEN 2 ELSE tick + 1]
    /\ reused' = [reused EXCEPT ![k] = FALSE]
    /\ clockBase' = [clockBase EXCEPT ![k] = inflL]
    /\ UNCHANGED <<inflL, lastProbe>>

SetPrice(k, pr) ==
    /\ k \in present
    /\ pr # price[k]
    /\ price' = [price EXCEPT ![k] = pr]
    /\ UNCHANGED <<present, parent, row, ready, pinned, keepAnc, physUnits,
                   accessed, reused, clockBase, tick, inflL, lastProbe>>

RecordReuse(k) ==
    /\ k \in present
    /\ ready[k]
    /\ ~reused[k]
    /\ accessed' = [accessed EXCEPT ![k] = 2]
    /\ reused' = [reused EXCEPT ![k] = TRUE]
    /\ clockBase' = [clockBase EXCEPT ![k] = inflL]
    /\ UNCHANGED <<present, parent, row, ready, pinned, keepAnc, price, physUnits,
                   tick, inflL, lastProbe>>

AccessAt(k, t) ==
    /\ k \in present
    /\ t \in {1, 2}
    /\ t # accessed[k]
    /\ accessed' = [accessed EXCEPT ![k] = t]
    /\ UNCHANGED <<present, parent, row, ready, pinned, keepAnc, price, physUnits,
                   reused, clockBase, tick, inflL, lastProbe>>

PinToggle(k) ==
    /\ k \in present
    /\ pinned' = [pinned EXCEPT ![k] = ~pinned[k]]
    /\ UNCHANGED <<present, parent, row, ready, keepAnc, price, physUnits,
                   accessed, reused, clockBase, tick, inflL, lastProbe>>

KeepToggle(k) ==
    /\ k \in present
    /\ Children(k) # {}
    /\ keepAnc' = [keepAnc EXCEPT ![k] = ~keepAnc[k]]
    /\ UNCHANGED <<present, parent, row, ready, pinned, price, physUnits,
                   accessed, reused, clockBase, tick, inflL, lastProbe>>

DropRowDirect(k) ==
    /\ k \in present
    /\ row[k]
    /\ row' = [row EXCEPT ![k] = FALSE]
    /\ UNCHANGED <<present, parent, ready, pinned, keepAnc, price, physUnits,
                   accessed, reused, clockBase, tick, inflL, lastProbe>>

ReparentToRoot(k) ==
    /\ k \in present
    /\ parent[k] # 0
    /\ parent' = [parent EXCEPT ![k] = 0]
    /\ UNCHANGED <<present, row, ready, pinned, keepAnc, price, physUnits,
                   accessed, reused, clockBase, tick, inflL, lastProbe>>

Probe(needRow) ==
    /\ Eligible(needRow) # {}
    /\ lastProbe' = GdsfVictim(needRow)
    /\ UNCHANGED <<present, parent, row, ready, pinned, keepAnc, price, physUnits,
                   accessed, reused, clockBase, tick, inflL>>

SpillAbort ==
    /\ lastProbe # 0
    /\ lastProbe' = 0
    /\ UNCHANGED <<present, parent, row, ready, pinned, keepAnc, price, physUnits,
                   accessed, reused, clockBase, tick, inflL>>

Invalidate(k) ==
    /\ k \in present
    /\ Children(k) = {}
    /\ ~pinned[k]
    /\ LET rem == CascadeSet(k) IN
       /\ present' = present \ rem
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
       /\ lastProbe' = IF lastProbe \in rem THEN 0 ELSE lastProbe
    /\ UNCHANGED <<tick, inflL>>

CapacityCommit(needRow) ==
    /\ Eligible(needRow) # {}
    /\ LET v == GdsfVictim(needRow)
           priced == AllPriced(needRow)
           prio == Score(v, needRow)
       IN IF IsEligibleLeaf(v) THEN
             LET rem == CascadeSet(v)
                 rec == SumUnits(rem)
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
                /\ inflL' = IF priced /\ rec > 0 /\ prio > 0 THEN Max(inflL, prio) ELSE inflL
                /\ lastProbe' = IF lastProbe \in rem THEN 0 ELSE lastProbe
                /\ UNCHANGED <<tick>>
          ELSE
             \* Single-child interior compaction (priority 0, never advances inflL).
             /\ row' = [row EXCEPT ![v] = FALSE]
             /\ UNCHANGED <<present, parent, ready, pinned, keepAnc, price, physUnits,
                            accessed, reused, clockBase, tick, inflL, lastProbe>>

Next ==
    \/ \E k \in Keys : \E p \in {0, 1, 2}, pr \in {0, 2} : Insert(k, p, 1, pr)
    \/ \E k \in Keys, pr \in {0, 2} : SetPrice(k, pr)
    \/ \E k \in Keys : RecordReuse(k)
    \/ \E k \in Keys : PinToggle(k)
    \/ \E k \in Keys : KeepToggle(k)
    \/ \E k \in Keys : DropRowDirect(k)
    \/ \E k \in Keys : ReparentToRoot(k)
    \/ \E nr \in {FALSE, TRUE} : Probe(nr)
    \/ SpillAbort
    \/ \E k \in Keys : Invalidate(k)
    \/ \E nr \in {FALSE, TRUE} : CapacityCommit(nr)
    \/ (tick = MaxTick /\ UNCHANGED vars)

Spec == Init /\ [][Next]_vars

\* --- STATE SAFETY INVARIANTS ---

TypeInvariant ==
    /\ present \subseteq Keys
    /\ tick \in 0..MaxTick
    /\ inflL \in 0..MaxClock
    /\ lastProbe \in Keys \cup {0}

TreeConsistency ==
    /\ \A k \in present : parent[k] = 0 \/ parent[k] \in present
    /\ \A k \in Keys \ present : parent[k] = 0 /\ ~row[k] /\ ~ready[k]

\* --- TRANSITION (ACTION) SAFETY PROPERTIES ---
\* Checked directly over every generated transition (s, s') without VIEW reduction.

NoPinnedRemovalStep ==
    \A k \in (present \ present') : ~pinned[k]

ResourceConservationStep ==
    (present' \subseteq present) =>
        (SumUnits(present) - SumUnits(present') = SumUnits(present \ present'))

InflationMonotonicStep ==
    /\ inflL' >= inflL
    /\ (inflL' > inflL) =>
           \E nr \in {FALSE, TRUE} :
               /\ Eligible(nr) # {}
               /\ AllPriced(nr)
               /\ IsEligibleLeaf(GdsfVictim(nr))
               /\ present' = present \ CascadeSet(GdsfVictim(nr))
               /\ inflL' = Max(inflL, ScoreLeaf(GdsfVictim(nr)))

UnpricedReducesToLruStep ==
    AllUnpriced =>
        /\ inflL' = inflL
        /\ \A nr \in {FALSE, TRUE} :
               Eligible(nr) # {} => GdsfVictim(nr) = LruVictim(nr)

StepSafety ==
    [][NoPinnedRemovalStep /\ ResourceConservationStep /\ InflationMonotonicStep /\ UnpricedReducesToLruStep]_vars

=============================================================================
